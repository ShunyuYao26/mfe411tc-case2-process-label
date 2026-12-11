"""Compare five fixed configurations using the existing development folds only."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter
import tomllib

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from development_figures import plot_results

PROJECT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((PROJECT / "stage2_config.toml").read_text(encoding="utf-8-sig"))
FACTORIES = {"Majority": DummyClassifier, "Logistic": LogisticRegression,
             "Tree": DecisionTreeClassifier, "Forest": RandomForestClassifier,
             "XGBoost": XGBClassifier}
REFERENCE = json.loads((PROJECT / "reference.json").read_text(encoding="utf-8"))


def save(frame, path):
    """Preserve probabilities at round-trip precision."""
    frame.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def development(source, manifest_path):
    """Skip held-out data lines at parsing time; manifest record numbers start at one."""
    for path, key in [(source, "data_sha256"), (manifest_path, "manifest_sha256")]:
        if sha256(path.read_bytes()).hexdigest() != CONFIG[key]:
            raise ValueError(f"Unexpected input version: {path.name}")
    manifest = pd.read_csv(manifest_path)
    assert manifest.record.tolist() == list(range(1, len(manifest) + 1))
    dev = manifest.loc[manifest.partition.eq("development")].reset_index(drop=True)
    test = manifest.loc[manifest.partition.eq("test")]
    assert set(dev.x_group).isdisjoint(test.x_group)
    assert set(dev.validation_fold) == {1, 2, 3, 4}
    assert dev.groupby("x_group").validation_fold.nunique().eq(1).all()
    data = pd.read_csv(source, skiprows=test.record.tolist())
    y = data.pop("Y")
    assert len(dev) == len(data) == 2238 and np.isfinite(data.to_numpy()).all()
    # Check the fixed identifier against the actual complete input tuple in both directions.
    keys = data.groupby(list(data.columns), sort=False).ngroup()
    mapping = pd.DataFrame({"group": dev.x_group, "key": keys}).drop_duplicates()
    assert mapping.group.is_unique and mapping.key.is_unique and len(mapping) == 2045
    return dev, data, y


def training_fields(train):
    """Retain the first exact copy in CSV order, using training rows alone."""
    keep, audit = [], []
    for field in train:
        duplicate = next((a for a in keep if train[field].eq(train[a]).all()), None)
        if train[field].nunique() <= 1:
            state = "constant"
        elif duplicate is not None:
            state = "duplicate"
        else:
            state = "retained"
            keep.append(field)
        audit.append(dict(field=field, action=state, copy_of=duplicate))
    return keep, audit


def metrics(frame, weights=None):
    """Labels always follow the numeric order [0, 1]."""
    y, pred = frame.y, frame.pred
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0,
                                                 sample_weight=weights)
    out = dict(macro_f1=float(f.mean()), accuracy=accuracy_score(y, pred, sample_weight=weights),
               balanced_accuracy=balanced_accuracy_score(y, pred, sample_weight=weights),
               ap=average_precision_score(y, frame.p1, sample_weight=weights))
    for i in (0, 1):
        out.update({f"precision_{i}": p[i], f"recall_{i}": r[i], f"f1_{i}": f[i]})
    return out


def collect_scores(oof):
    """Summarize each weighting separately, never averaging pooled OOF with fold scores."""
    per_fold, pooled = [], []
    for model, frame in oof.groupby("model", sort=False):
        for mode in ["row", "group"]:
            weights = (1 / frame.groupby("x_group").record.transform("size")
                       if mode == "group" else pd.Series(1., index=frame.index))
            key = dict(model=model, weighting=mode)
            pooled.append({**key, **metrics(frame, weights)})
            for fold, rows in frame.groupby("validation_fold"):
                per_fold.append({**key, "fold": fold, **metrics(rows, weights.loc[rows.index])})
    folds = pd.DataFrame(per_fold)
    measures = [c for c in folds.columns if c not in ("model", "weighting", "fold")]
    summary = folds.groupby(["model", "weighting"], sort=False)[measures].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    return folds, summary.reset_index(), pd.DataFrame(pooled)


def interpret_winner(winner, fitted, x, y, meta):
    """Jointly permute related raw fields within the held-out validation fold."""
    fields = x.columns.tolist()
    families = {"Grinding settings": fields[:8], "Knife pressures": fields[8:14]+fields[19:],
                "Disc use counts": fields[14:18], "Post-grinding vacuum": fields[18:19]}
    assert sorted(sum(families.values(), [])) == sorted(fields)
    rows = []
    for fold in range(1, 5):
        model, keep = fitted[winner, fold]
        mask = meta.validation_fold.eq(fold)
        valid = x.loc[mask, keep]
        base = f1_score(y[mask], model.predict(valid), average="macro")
        rng = np.random.default_rng(CONFIG["permutation_seed"] + fold)
        for repeat in range(1, CONFIG["permutation_repeats"] + 1):
            order = rng.permutation(len(valid))
            for family, members in families.items():
                use = [c for c in members if c in keep]
                shuffled = valid.copy()
                shuffled[use] = valid[use].iloc[order].to_numpy()
                score = f1_score(y[mask], model.predict(shuffled), average="macro")
                rows.append(dict(fold=fold, repeat=repeat, family=family, baseline=base,
                                 permuted=score, drop=base-score))
    return pd.DataFrame(rows)


def analyze_errors(winner_rows):
    """Describe error slices and pick median-confidence errors in each direction."""
    slices, examples = [], []
    for kind in ["multiplicity", "count_band"]:
        for level, s in winner_rows.groupby(kind):
            tn, fp, fn, tp = confusion_matrix(s.y, s.pred, labels=[0, 1]).ravel()
            slices.append(dict(slice=kind, level=level, rows=len(s), tn=tn, fp=fp, fn=fn, tp=tp,
                               recall_0=tn/(tn+fp) if tn+fp else np.nan,
                               recall_1=tp/(tp+fn) if tp+fn else np.nan))
    wrong = winner_rows[winner_rows.y.ne(winner_rows.pred)].copy()
    for _, s in wrong.groupby("y"):
        confidence = np.where(s.pred == 1, s.p1, s.p0)
        order = s.assign(distance=abs(confidence-np.median(confidence))).sort_values(["distance", "record"])
        examples.append(order.iloc[0].drop("distance"))
    return pd.DataFrame(slices), pd.DataFrame(examples)


def run(outdir, source, manifest_path):
    """Replay fixed development models and verify the historical decision."""
    outdir.mkdir(parents=True, exist_ok=True)
    meta, x, y = development(source, manifest_path)
    counter = x.columns[17]  # The source fingerprint fixes the diagnostic column order.
    oof, features, coefficients, times, checks, fitted = [], [], [], [], [], {}
    for fold in range(1, 5):
        valid = meta.validation_fold.eq(fold)
        train = ~valid
        gt, gv = set(meta.loc[train, "x_group"]), set(meta.loc[valid, "x_group"])
        assert gt.isdisjoint(gv)
        limits = x.loc[train, counter].quantile([1/3, 2/3]).to_numpy()
        checks.append(dict(fold=fold, train_rows=train.sum(), valid_rows=valid.sum(),
                           train_groups=len(gt), valid_groups=len(gv), overlap=len(gt & gv),
                           y1_valid=int(y[valid].sum()), cf2b_lower=limits[0], cf2b_upper=limits[1]))
        for name in CONFIG["priority"]:
            model = FACTORIES[name](**CONFIG["models"][name])
            if name == "Logistic":
                model = make_pipeline(StandardScaler(), model)
            start = perf_counter()
            keep, audit = training_fields(x.loc[train])
            model.fit(x.loc[train, keep], y[train])
            times.append(dict(model=name, fold=fold, fit_seconds=perf_counter()-start))
            fitted[name, fold] = (model, keep)
            if name == "Majority":
                features.extend(dict(fold=fold, **a) for a in audit)
            if name == "Logistic":
                coefficients.extend(dict(fold=fold, field=k, coefficient=v)
                                    for k, v in zip(keep, model[-1].coef_[0], strict=True))
            assert list(model.classes_) == [0, 1]
            xv = x.loc[valid, keep]
            prob = model.predict_proba(xv)
            pred = model.predict(xv)
            frame = meta.loc[valid, ["record", "x_group", "validation_fold"]].copy()
            frame["model"], frame["y"], frame["pred"] = name, y[valid], pred
            frame["p0"], frame["p1"] = prob[:, 0].astype(float), prob[:, 1].astype(float)
            frame["multiplicity"] = np.where(frame.x_group.duplicated(keep=False), "repeated", "single")
            frame["count_band"] = pd.cut(x.loc[valid, counter], [-np.inf, *limits, np.inf],
                                         labels=["low", "mid", "high"])
            oof.append(frame)
    oof = pd.concat(oof, ignore_index=True).sort_values(["model", "record"]).reset_index(drop=True)
    folds, comparison, pooled = collect_scores(oof)
    scores = comparison.loc[comparison.weighting.eq("row")].set_index("model").macro_f1_mean
    winner = REFERENCE["locked_model"]
    eligible = [n for n in CONFIG["priority"] if scores.max()-scores[n] <= CONFIG["tolerance"]]
    if eligible[0] != winner:
        raise ValueError("Development replay differs from the recorded lock. Stopping before holdout evaluation.")
    importance = interpret_winner(winner, fitted, x, y, meta)
    slices, examples = analyze_errors(oof[oof.model == winner])
    cms = []
    for name, rows in oof.groupby("model"):
        tn, fp, fn, tp = confusion_matrix(rows.y, rows.pred, labels=[0, 1]).ravel()
        cms.append(dict(model=name, tn=tn, fp=fp, fn=fn, tp=tp))
    tables = {"oof_predictions": oof, "fold_metrics": folds, "comparison": comparison,
              "pooled_metrics": pooled, "confusion": pd.DataFrame(cms), "fit_times": pd.DataFrame(times),
              "fold_check": pd.DataFrame(checks), "field_audit": pd.DataFrame(features),
              "logistic_coefficients": pd.DataFrame(coefficients), "permutation": importance,
              "error_slices": slices, "error_examples": examples}
    for filename, frame in tables.items():
        save(frame, outdir / f"{filename}.csv")
    # Only derive the schema for later refitting; do not fit a full-development classifier here.
    retained, _ = training_fields(x)
    lock = dict(selected=winner, mean_macro_f1=scores[winner], highest_mean=scores.max(),
                priority=CONFIG["priority"], tolerance=CONFIG["tolerance"],
                raw_fields=list(x.columns), retained_fields=retained, parameters=CONFIG["models"][winner],
                scale=(winner == "Logistic"), decision="native predict", labels=[0, 1],
                config_sha256=sha256((PROJECT/"stage2_config.toml").read_bytes()).hexdigest(),
                input_sha256=CONFIG["data_sha256"], manifest_sha256=CONFIG["manifest_sha256"])
    (outdir/"selection.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    env = dict(os=platform.platform(), python=platform.python_version(), threads=1,
               packages={p: version(p) for p in ["numpy","pandas","scikit-learn","xgboost",
                                                  "scipy","matplotlib","threadpoolctl"]})
    (outdir/"environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    plot_results(outdir, CONFIG["priority"], winner, folds, pd.DataFrame(cms), importance)
    print(f"Verified locked {winner}; mean development macro-F1 {scores[winner]:.8f}")
