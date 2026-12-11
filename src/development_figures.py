"""Plot only grouped development-validation evidence, using English figure labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_results(out, priority, winner, folds, confusion, importance):
    """Dots are paired folds; the black tick indicates their arithmetic mean."""
    main = folds[folds.weighting == "row"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    colors = ["#246980", "#A54822", "#4D7250", "#76528A"]
    for i, fold in enumerate(range(1, 5)):
        scores = main[main.fold == fold].set_index("model").loc[priority]
        ax.scatter(scores.macro_f1, np.arange(5)+(i-1.5)*.12, color=colors[i], s=32,
                   label=f"Fold {fold}", zorder=3)
    means = main.groupby("model").macro_f1.mean().loc[priority]
    ax.scatter(means, np.arange(5), marker="|", s=220, color="black", label="Mean")
    ax.set(yticks=range(5), yticklabels=priority, xlabel="Validation macro-F1",
           title="Five fixed configurations on the same four folds")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.1), ncol=5, frameon=False)
    fig.savefig(out/"model_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(11.5, 3.0), layout="constrained")
    cms = confusion.set_index("model")
    for ax, name in zip(axes, priority, strict=True):
        matrix = cms.loc[name, ["tn", "fp", "fn", "tp"]].to_numpy().reshape(2, 2).astype(int)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=cms.tn.max())
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, str(value), ha="center", va="center",
                    color="white" if value > .6*cms.tn.max() else "black")
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1], xlabel="Predicted Y")
    axes[0].set_ylabel("Recorded Y")
    fig.suptitle("Pooled out-of-fold counts · 2,238 development records per model")
    fig.savefig(out/"confusion_matrices.png", dpi=150)
    plt.close(fig)

    per_fold = importance.groupby(["family", "fold"])["drop"].mean().unstack()
    per_fold = per_fold.loc[per_fold.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    for i, fold in enumerate(range(1, 5)):
        ax.scatter(per_fold[fold], np.arange(len(per_fold))+(i-1.5)*.13, s=35,
                   color=colors[i], label=f"Fold {fold}")
    ax.axvline(0, color="gray", linewidth=1)
    ax.set(yticks=range(len(per_fold)), yticklabels=per_fold.index,
           xlabel="Drop in validation macro-F1 (mean of 10 permutations)",
           title=f"{winner} · joint permutation of each process-variable family")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.1), ncol=4, frameon=False)
    fig.savefig(out/"family_contributions.png", dpi=150)
    plt.close(fig)
