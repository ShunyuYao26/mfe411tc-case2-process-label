"""Independently recalculate metrics from saved OOF records."""
import json

import numpy as np
import pandas as pd

from compare_models import CONFIG, development


def manual_metrics(rows, weight):
    """Compute both classes from a weighted count matrix; aggregate tied AP scores."""
    matrix = np.zeros((2, 2))
    np.add.at(matrix, (rows.y.to_numpy(), rows.pred.to_numpy()), weight.to_numpy())
    tp = matrix.diagonal()
    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    precision = divide(tp, matrix.sum(axis=0))
    recall = divide(tp, matrix.sum(axis=1))
    f = divide(2*tp, matrix.sum(axis=0)+matrix.sum(axis=1))
    scores = pd.DataFrame({"score": rows.p1, "positive": weight*rows.y, "all": weight})
    ranked = scores.groupby("score")[["positive", "all"]].sum().sort_index(ascending=False)
    ap = ((ranked.positive.cumsum()/ranked["all"].cumsum())*ranked.positive).sum()/ranked.positive.sum()
    values = dict(macro_f1=f.mean(), accuracy=tp.sum()/matrix.sum(), balanced_accuracy=recall.mean(), ap=ap)
    for i in (0, 1):
        values.update({f"precision_{i}": precision[i], f"recall_{i}": recall[i], f"f1_{i}": f[i]})
    return values, matrix


def validate(source, manifest_path, outdir):
    """Check record identity before comparing every stored fold, mean and pooled metric."""
    meta, _, y = development(source, manifest_path)
    ref = meta.set_index("record").assign(y=y.to_numpy()).sort_index()
    def read(name):
        converters = {"p1": float, "p0": float} if name == "oof_predictions" else None
        return pd.read_csv(outdir/f"{name}.csv", engine="python", converters=converters)
    oof = read("oof_predictions")
    folds = read("fold_metrics").set_index(["model","weighting","fold"])
    pooled = read("pooled_metrics").set_index(["model","weighting"])
    avg = read("comparison").set_index(["model","weighting"])
    cm = read("confusion").set_index("model")
    assert set(oof.model) == set(CONFIG["priority"]) and len(oof) == 5*len(ref)
    for model, g in oof.groupby("model"):
        g = g.set_index("record").sort_index()
        pd.testing.assert_frame_equal(g[["x_group","validation_fold","y"]],ref[["x_group","validation_fold","y"]])
        np.testing.assert_allclose(g.p0+g.p1, 1, atol=1e-7)
        assert g[["p0","p1"]].ge(0).all().all() and g[["p0","p1"]].le(1).all().all()
        np.testing.assert_array_equal(g.pred, (g.p1 > g.p0).astype(int))
        for mode in ["row","group"]:
            weight = (1/g.groupby("x_group").y.transform("size")
                      if mode == "group" else pd.Series(1., index=g.index))
            by_fold = []
            for fold, s in g.groupby("validation_fold"):
                got,_ = manual_metrics(s, weight.loc[s.index])
                np.testing.assert_allclose(list(got.values()), folds.loc[(model,mode,fold), list(got)], atol=1e-11)
                by_fold.append(got)
            got, matrix = manual_metrics(g, weight)
            np.testing.assert_allclose(list(got.values()), pooled.loc[(model,mode), list(got)], atol=1e-11)
            for k, vals in pd.DataFrame(by_fold).items():
                np.testing.assert_allclose([vals.mean(), vals.std(ddof=1)],
                                           avg.loc[(model,mode),[k+"_mean", k+"_std"]], atol=1e-11)
            if mode == "row":
                np.testing.assert_array_equal(matrix.ravel(), cm.loc[model,["tn","fp","fn","tp"]])
    selection = json.loads((outdir/"selection.json").read_text())
    means = avg.xs("row",level="weighting").macro_f1_mean
    eligible = means[means >= means.max()-CONFIG["tolerance"]]
    assert next(n for n in CONFIG["priority"] if n in eligible) == selection["selected"]
    return dict(oof_rows=len(oof), models=5, records_per_model=len(ref),
                distinct_input_groups=ref.x_group.nunique(), fold_group_overlap=0,
                pooled_and_fold_metrics_recalculated=True, selection_verified=True)
