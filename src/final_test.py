"""Replay the locked holdout procedure and independently check the resulting predictions."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from compare_models import (CONFIG, PROJECT, REFERENCE, development,
                            metrics, save, training_fields)
from verify_development import manual_metrics, validate

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_reference(root, stage):
    """Require byte agreement for platform-pinned outputs before releasing later stages."""
    for name, expected in REFERENCE["sha256"].items():
        if stage == "development" and name.startswith("stage3/"):
            continue
        if digest(root / "results" / name) != expected:
            raise ValueError(f"Locked reference mismatch: {name}")


def installed():
    """Capture package versions without machine-specific installation paths."""
    versions = {}
    for line in (PROJECT/"requirements.txt").read_text().splitlines():
        name, pin = line.split("==")
        actual = version(name)
        assert actual == pin, (name, actual, pin)
        versions[name] = actual
    return dict(python=platform.python_version(), platform=platform.platform(), packages=versions)


def preflight(source, root):
    """Use historical evidence, development labels, and raw X only for exact-key verification."""
    out = root / "results" / "stage2"
    manifest_path = root / "results" / "split_manifest.csv"
    check_reference(root, "development")
    lock = read_json(out/"selection.json")
    assert digest(PROJECT/"stage2_config.toml") == lock["config_sha256"]
    assert digest(manifest_path) == lock["manifest_sha256"] and digest(source) == lock["input_sha256"]
    assert lock["selected"] == "Forest" and lock["parameters"] == CONFIG["models"]["Forest"]
    assert lock["decision"] == "native predict" and lock["labels"] == [0, 1] and not lock["scale"]
    assert lock["priority"] == CONFIG["priority"] and lock["tolerance"] == CONFIG["tolerance"]
    env = installed()
    assert env["python"] == REFERENCE["python"]
    oof = validate(source, manifest_path, out)
    dev, x, _ = development(source, manifest_path)
    assert x.columns.tolist() == lock["raw_fields"] and len(x.columns) == 23
    keep, _ = training_fields(x)
    assert keep == lock["retained_fields"] and len(keep) == 19
    audited = pd.read_csv(out/"field_audit.csv", keep_default_na=False)
    for fold in range(1, 5):
        _, rows = training_fields(x.loc[dev.validation_fold.ne(fold)])
        actual = pd.DataFrame(rows).fillna("").reset_index(drop=True)
        stored = audited.loc[audited.fold.eq(fold), actual.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, stored, check_dtype=False)
    # This check never reads the holdout outcome column or constructs a holdout score.
    all_x = pd.read_csv(source, usecols=lock["raw_fields"])
    manifest = pd.read_csv(manifest_path)
    assert manifest.record.tolist() == list(range(1, len(all_x)+1))
    assert set(manifest.partition) == {"development", "test"}
    keys = all_x.groupby(lock["raw_fields"], sort=False).ngroup()
    membership = manifest.assign(exact_key=keys)
    assert membership.groupby("exact_key").x_group.nunique().eq(1).all()
    assert membership.groupby("x_group").exact_key.nunique().eq(1).all()
    assert membership.groupby("exact_key").partition.nunique().eq(1).all()
    assert membership.groupby("exact_key").validation_fold.nunique().eq(1).all()
    return dict(status="passed", recorded_utc=datetime.now(timezone.utc).isoformat(),
                development_evidence=oof, fold_field_maps_verified=4, exact_partition_overlap=0,
                raw_fields=lock["raw_fields"], retained_fields=keep, environment=env,
                code_review=[
                    "development() skips test records and removes Y before returning X.",
                    "Training uses only x.loc[train, keep]; fold-specific column filtering and scaling use training rows.",
                    "Validation predictions, model selection and permutation operate only on development rows.",
                    "Record order, split IDs, X group and diagnostic bands are outside the estimator matrix.",
                    "No code-generated label-derived predictor; upstream sensor provenance is unverified."])


def score_tables(frame):
    """Return both analysis weights, with supports on the same scale as each matrix."""
    summary, matrices = [], []
    for mode in ["row", "group"]:
        weight = (pd.Series(1., index=frame.index) if mode == "row"
                  else 1/frame.groupby("x_group").record.transform("size"))
        cm = confusion_matrix(frame.y, frame.pred, labels=[0, 1], sample_weight=weight)
        summary.append(dict(weighting=mode, rows=len(frame), groups=frame.x_group.nunique(),
                            support_0=cm[0].sum(), support_1=cm[1].sum(), correct=cm.trace(),
                            incorrect=cm.sum()-cm.trace(), **metrics(frame, weight)))
        for label in (0, 1):
            matrices.append(dict(weighting=mode, actual_Y=label, predicted_Y_0=cm[label, 0],
                                 predicted_Y_1=cm[label, 1]))
    return pd.DataFrame(summary), pd.DataFrame(matrices)


def evaluate(source, root, check):
    """Fit on all development rows, persist the model, then evaluate the original test rows."""
    base = root / "results" / "stage3"
    final = base / "final"
    manifest_path = root / "results" / "split_manifest.csv"
    lock_path = root / "results" / "stage2" / "selection.json"
    base.mkdir()
    write_json(base/"preflight.json", check)
    assert installed() == check["environment"]
    lock = read_json(lock_path)
    dev, x, y = development(source, manifest_path)
    keep, _ = training_fields(x)
    assert keep == lock["retained_fields"]
    # Exclusive reservation and atomic directory publication avoid mixing independent runs.
    marker = base/"evaluation.inprogress"
    with marker.open("x"):
        pass
    try:
        with TemporaryDirectory(dir=base) as tmp:
            dest = Path(tmp)/"final"
            dest.mkdir()
            model = RandomForestClassifier(**lock["parameters"])
            with threadpool_limits(limits=1):
                model.fit(x[keep], y)
            assert model.feature_names_in_.tolist() == keep and model.classes_.tolist() == [0, 1]
            joblib.dump(model, dest/"random_forest.joblib", compress=3)
            save(dev, dest/"training_manifest.csv")
            write_json(dest/"configuration.json", dict(lock=lock, resolved_parameters=model.get_params(),
                       environment=check["environment"], training_rows=len(dev),
                       training_groups=int(dev.x_group.nunique()), threads=1,
                       trained_on="development", timestamp_utc=datetime.now(timezone.utc).isoformat()))
            test = pd.read_csv(manifest_path).query("partition == 'test'").reset_index(drop=True)
            held = pd.read_csv(source, skiprows=dev.record.tolist())
            assert len(test) == len(held) == 560 and list(held.drop(columns="Y")) == lock["raw_fields"]
            fitted = joblib.load(dest/"random_forest.joblib")
            # Native decisions and the associated probabilities belong to one fixed evaluation.
            xv = held[keep]
            frame = test[["record", "x_group"]].copy()
            frame["pred"] = fitted.predict(xv)
            frame[["p0", "p1"]] = fitted.predict_proba(xv)
            frame["y"] = held.Y
            frame = frame[["record", "x_group", "y", "pred", "p0", "p1"]]
            save(frame, dest/"test_predictions.csv")
            summary, matrices = score_tables(frame)
            save(summary, dest/"metrics.csv")
            save(matrices, dest/"confusion.csv")
            hashes = {p.name: digest(p) for p in sorted(dest.iterdir())}
            write_json(dest/"sha256.json", hashes)
            dest.rename(final)
    finally:
        marker.unlink()
    print("Locked holdout replay saved.")


def verify(source, root):
    """Reconcile stored predictions against source IDs and labels without calling the model."""
    base = root / "results" / "stage3"
    final = base / "final"
    manifest_path = root / "results" / "split_manifest.csv"
    lock_path = root / "results" / "stage2" / "selection.json"
    check_reference(root, "all")
    hashes = read_json(final/"sha256.json")
    for name, h in hashes.items():
        assert digest(final/name) == h, name
    config = read_json(final/"configuration.json")
    assert config["lock"] == read_json(lock_path)
    model = joblib.load(final/"random_forest.joblib")
    assert model.get_params() == config["resolved_parameters"]
    assert model.feature_names_in_.tolist() == config["lock"]["retained_fields"]
    assert model.classes_.tolist() == [0, 1] and len(model.estimators_) == 200
    manifest = pd.read_csv(manifest_path)
    dev = manifest.loc[manifest.partition.eq("development")].reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.read_csv(final/"training_manifest.csv"), dev)
    frame = pd.read_csv(final/"test_predictions.csv", converters={"p0": float, "p1": float})
    hold = manifest.loc[manifest.partition.eq("test"), ["record", "x_group"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[["record", "x_group"]], hold)
    with source.open(encoding="utf-8-sig", newline="") as src:
        labels = {i: int(row["Y"]) for i, row in enumerate(csv.DictReader(src), 1)}
    np.testing.assert_array_equal(frame.y, frame.record.map(labels))
    assert frame.record.is_unique and frame[["p0","p1"]].apply(lambda col: col.between(0,1).all()).all()
    np.testing.assert_allclose(frame.p0 + frame.p1, 1., atol=1e-12, rtol=0)
    np.testing.assert_array_equal(frame.pred, (frame.p1 > frame.p0).astype(int))
    summary = pd.read_csv(final/"metrics.csv").set_index("weighting")
    matrix = pd.read_csv(final/"confusion.csv").set_index(["weighting", "actual_Y"])
    for mode in ["row", "group"]:
        weights = (pd.Series(1., index=frame.index) if mode == "row"
                   else frame.x_group.map(1/frame.x_group.value_counts()))
        vals, cm = manual_metrics(frame, weights)
        vals.update(support_0=cm[0].sum(), support_1=cm[1].sum(), correct=cm.trace(),
                    incorrect=cm.sum()-cm.trace(), rows=len(frame), groups=frame.x_group.nunique())
        np.testing.assert_allclose(summary.loc[mode, list(vals)], list(vals.values()), atol=1e-10, rtol=0)
        np.testing.assert_allclose(matrix.loc[mode].sort_index().to_numpy(), cm, atol=1e-10, rtol=0)
    return dict(status="passed", test_records=len(frame),
               test_groups=int(frame.x_group.nunique()), source_labels_matched=True,
               probability_and_decision_checks=True, row_and_group_metrics_recalculated=True,
               group_and_row_matrices_recalculated=True, model_and_training_manifest_verified=True,
               final_files_sha256=hashes,
               preflight_sha256=digest(base/"preflight.json"), verified_utc=datetime.now(timezone.utc).isoformat())

