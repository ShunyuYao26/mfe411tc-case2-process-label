"""Rebuild the local Case 2 audit, split manifest, and aggregate figures."""

from hashlib import sha256
from itertools import combinations
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


SOURCE_SHA256 = "55819e9b269b397094bc7d62c8e8717ca9ea96d7801b2ecf129eb70878aa9223"
SEED = 411


def save_table(tables, frame, filename):
    """Use a stable float format and preserve readable headers in Excel."""
    frame.to_csv(tables / filename, index=False, encoding="utf-8-sig",
                 float_format="%.10g", lineterminator="\n")


def split_groups(tables, x, y, groups):
    """Freeze the first outer fold and assign validation folds only in development."""
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev, test = next(outer.split(x, y, groups))
    # A group ID comes solely from exact numeric X values. Y only balances folds.
    manifest = pd.DataFrame({"record": np.arange(1, len(x) + 1), "x_group": groups,
                             "partition": "development", "validation_fold": 0})
    manifest.loc[test, "partition"] = "test"
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 1)
    for fold, (_, valid) in enumerate(inner.split(x.iloc[dev], y.iloc[dev], groups.iloc[dev]), 1):
        manifest.loc[dev[valid], "validation_fold"] = fold
    assert manifest.loc[dev, "validation_fold"].between(1, 4).all()
    assert manifest.groupby("x_group").validation_fold.nunique().eq(1).all()
    assert set(manifest.loc[test, "x_group"]).isdisjoint(manifest.loc[dev, "x_group"])
    rows = []
    for name, idx in [("development_total", dev), ("test", test)] + [
        (f"validation_{i}", manifest.index[manifest.validation_fold == i]) for i in range(1, 5)
    ]:
        counts = y.iloc[idx].value_counts()
        assert set(counts.index) == {0, 1}
        rows.append((name, len(idx), groups.iloc[idx].nunique(), counts[0], counts[1],
                     counts[1] / len(idx)))
    save_table(tables, manifest, "split_manifest.csv")
    save_table(tables, pd.DataFrame(rows, columns=["partition", "rows", "x_groups", "y0", "y1",
                                          "y1_share"]), "split_summary.csv")
    return dev


def describe_fields(tables, data):
    """Profile physical types, frequencies, quartiles and per-input Tukey flags."""
    records = []
    any_flag = pd.Series(False, index=data.index)
    for name, s in data.items():
        finite = s[np.isfinite(s)]
        q1, med, q3 = finite.quantile([.25, .5, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        counts = s.value_counts()
        below, above = (s < lo).sum(), (s > hi).sum()
        if name != "Y":
            any_flag |= (s < lo) | (s > hi)
        records.append(dict(field=name, role="target" if name == "Y" else "input",
                            dtype=str(s.dtype), distinct=s.nunique(), missing=s.isna().sum(),
                            pos_inf=(s == np.inf).sum(), neg_inf=(s == -np.inf).sum(),
                            mode=counts.index[0], mode_count=counts.iloc[0],
                            minimum=finite.min(), q1=q1, median=med, q3=q3, maximum=finite.max(),
                            mean=finite.mean(), std=finite.std(), iqr=iqr,
                            lower_fence=lo if name != "Y" else None,
                            upper_fence=hi if name != "Y" else None,
                            below=below if name != "Y" else None,
                            above=above if name != "Y" else None))
    save_table(tables, pd.DataFrame(records), "field_profile.csv")
    return int(any_flag.sum())


def feature_pairs(tables, x):
    """Compare exact values separately from linear and rank correlation."""
    linear, rank = x.corr(), x.rank().corr()
    records = []
    for a, b in combinations(x.columns, 2):
        mismatch = int(x[a].ne(x[b]).sum())
        records.append((a, b, linear.loc[a, b], rank.loc[a, b], mismatch, mismatch == 0))
    pairs = pd.DataFrame(records, columns=["field_a", "field_b", "pearson", "spearman",
                                          "rows_differ", "identical"])
    save_table(tables, pairs, "feature_pairs.csv")
    return pairs


def make_figures(figures, blocks, dev_data, counter_fields):
    """Show the order diagnostic and development-only class-conditional distributions."""
    teal, orange = "#176B78", "#A34120"
    fig, ax = plt.subplots(figsize=(8.6, 4.3), layout="constrained")
    bars = ax.bar(blocks.block, 100 * blocks.y1_share, color=teal, width=.62)
    ax.bar_label(bars, labels=[f"{100*p:.1f}%" for p in blocks.y1_share], padding=4)
    ax.set(xlabel="Consecutive fifth of CSV records (original file order)",
           ylabel="Records labelled Y=1 (%)", ylim=(0, 85), xticks=range(1, 6),
           title="Label balance changes across the file")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures / "label_by_file_order.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.7), layout="constrained", sharex=True)
    bins = np.linspace(0, 100000, 21)
    for ax, field, label in zip(axes.flat, counter_fields, ["Counter 1", "Counter 2", "Counter 3", "Counter 4"]):
        for cls, color in [(0, teal), (1, orange)]:
            vals = dev_data.loc[dev_data.Y == cls, field]
            ax.hist(vals, bins=bins, weights=np.full(len(vals), 100 / len(vals)),
                    histtype="step", linewidth=1.9, color=color, label=f"Y={cls}")
        ax.set_title(label, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.ticklabel_format(style="plain", axis="x")
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Grinding-disc use count")
    fig.supylabel("Share within each label (%)")
    fig.suptitle("Grinding-disc counts by label in the development set")
    fig.savefig(figures / "development_disc_counts.png", dpi=155)
    plt.close(fig)


def run(source, root):
    """Rebuild the fixed manifest and local diagnostics from the versioned source."""
    tables, figures = root / "results", root / "figures"
    # Record numbers refer to the supplied file in exactly this order.
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Input checksum changed. Review the data version and split protocol.")
    data = pd.read_csv(source)
    assert data.columns.is_unique and data.select_dtypes(include="number").shape == data.shape
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    flagged = describe_fields(tables, data)
    x, y = data.drop(columns="Y"), data["Y"]
    assert np.isfinite(data.to_numpy()).all() and set(y.unique()) == {0, 1}
    groups = x.groupby(list(x.columns), sort=False, dropna=False).ngroup() + 1
    counts = pd.crosstab(groups, y).rename(columns={0: "n0", 1: "n1"})
    composition = counts.value_counts().rename("groups").reset_index().sort_values(["n0", "n1"])
    composition["rows"] = (composition.n0 + composition.n1) * composition.groups
    save_table(tables, composition, "group_composition.csv")
    mixed = counts.n0.gt(0) & counts.n1.gt(0)
    pairs = feature_pairs(tables, x)
    dev = split_groups(tables, x, y, groups)
    # Equal-width file-position bins are a diagnostic, never a time or model input.
    position = pd.qcut(np.arange(len(data)), 5, labels=False) + 1
    blocks = y.groupby(position).agg(rows="size", y1="sum", y1_share="mean").rename_axis("block").reset_index()
    blocks["y0"] = blocks.rows - blocks.y1
    blocks["last_record"] = blocks.rows.cumsum()
    blocks["first_record"] = blocks.last_record - blocks.rows + 1
    count_b = x.iloc[:, 17]
    blocks["cf2_b_min"] = count_b.groupby(position).min().to_numpy()
    blocks["cf2_b_max"] = count_b.groupby(position).max().to_numpy()
    save_table(tables, blocks, "file_order.csv")
    # Supervised EDA is confined to development rows. Constants have undefined r.
    dev_data = data.iloc[dev]
    dev_x = dev_data.drop(columns="Y")
    corr = dev_x.loc[:, dev_x.nunique() > 1].corrwith(dev_data.Y)
    associations = pd.DataFrame({"pearson_with_y": corr.reindex(x.columns),
                                 "median_y0": dev_x[dev_data.Y == 0].median(),
                                 "median_y1": dev_x[dev_data.Y == 1].median()})
    save_table(tables, associations.rename_axis("field").reset_index(), "development_associations.csv")
    # The input digest fixes column order; four adjacent inputs are disc counters.
    counters = list(x.columns[14:18])
    make_figures(figures, blocks, dev_data, counters)
    summary = dict(input_sha256=digest, rows=len(data), inputs=x.shape[1],
                   missing=int(data.isna().sum().sum()), infinite=int(np.isinf(data).sum().sum()),
                   y0=int((y == 0).sum()), y1=int((y == 1).sum()),
                   constant_inputs=x.columns[x.nunique() == 1].tolist(),
                   unique_full_rows=len(data.drop_duplicates()), unique_inputs=len(counts),
                   extra_full_rows=int(data.duplicated().sum()),
                   all_repeated_full_rows=int(data.duplicated(keep=False).sum()),
                   repeated_x_groups=int((counts.sum(axis=1) > 1).sum()),
                   mixed_groups=int(mixed.sum()), mixed_rows=int(counts[mixed].sum().sum()),
                   identical_input_pairs=int(pairs.identical.sum()),
                   strong_pearson_pairs=int((pairs.pearson.abs() >= .90).sum()),
                   cf2_b_decreases_in_file=int(count_b.diff().lt(0).sum()),
                   cf2_b_adjacent_ties=int(count_b.diff().eq(0).sum()),
                   inputs_identical_to_y=[c for c in x if x[c].eq(y).all()],
                   rows_with_any_input_iqr_flag=flagged,
                   outer_seed=SEED, inner_seed=SEED + 1)
    assert len(data) == composition.rows.sum() and len(counts) == composition.groups.sum()
    (tables / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Audit complete: {len(data)} records.")
