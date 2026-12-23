import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.decomposition import PCA

from src.settings import OUT, read

INK, TEAL, BLUE, CORAL = "#142a42", "#008477", "#345bc7", "#d05738"
plt.rcParams.update(
    {
        "figure.facecolor": "#f7f9fc",
        "axes.facecolor": "#f7f9fc",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a9b9c9",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def finish(fig, title, path):
    fig.suptitle(title, x=0.04, ha="left", fontsize=17, weight="bold")
    fig.tight_layout(pad=2)
    fig.savefig(OUT / path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def exploration():
    stats = read(OUT / "dataset.json")
    n = np.array(sorted(stats["counts"].values(), reverse=True))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    labels = ["1", "2", "3–4", "5–9", "10–19", "20+"]
    counts = np.histogram(n, [1, 2, 3, 5, 10, 20, n.max() + 1])[0]
    bars = ax[0].bar(labels, counts, color=[CORAL] + [BLUE] * 5)
    ax[0].bar_label(bars, padding=3)
    ax[0].set(
        ylim=(0, max(counts) * 1.17),
        xlabel="Photos per identity",
        ylabel="People",
        title="Most identities have one photo",
    )

    ax[1].loglog(np.arange(1, len(n) + 1), n, color=TEAL, lw=2)
    ax[1].set(
        xlabel="Identity rank (log scale)",
        ylabel="Photos (log scale)",
        title=f"The largest class has {n.max()} photos",
    )
    finish(
        fig,
        f"LFW Deep-funneled   /   {len(n):,} people · {sum(n):,} images · 250 × 250 px",
        "distribution.png",
    )


def training():
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fields = [
        ("train_loss", "Mined loss"),
        ("val_loss", "Fixed validation triplet loss"),
        ("val_auc", "Validation ROC AUC"),
        ("candidate_active_pct", "All active candidates (%)"),
        ("genuine", "Mean genuine distance"),
        ("impostor", "Mean impostor distance"),
    ]
    for r, color in zip(
        read(OUT / "selection.json")["trials"], [TEAL, CORAL, "#897db1", BLUE, "#c48011"]
    ):
        rows = read(OUT / (r["run"] + ".json"))
        for ax, (key, title) in zip(axes.flat, fields):
            ax.plot(
                [row["epoch"] for row in rows],
                [row[key] for row in rows],
                ".-",
                color=color,
                label=r["run"],
            )
            ax.set(xlabel="Epoch", title=title)
    axes[0, 2].legend(fontsize=8)
    finish(fig, "Online mining   /   identical seed and validation pairs", "training.png")


def verification(data, z, pairs, y, d, t, fpr, tpr, auc, cm):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    a, b, c = axes
    a.plot(fpr, tpr, lw=2, color=BLUE, label=f"AUC {auc:.3f}")
    a.plot([0, 1], [0, 1], "--", color="#8d99ac")
    a.scatter(
        cm[0, 1] / cm[0].sum(),
        cm[1, 1] / cm[1].sum(),
        color=CORAL,
        zorder=3,
        label="Frozen threshold",
    )
    a.set(xlabel="False accept rate", ylabel="True accept rate", title="Verification ROC")
    a.legend()
    for k, col, label in [(1, TEAL, "Genuine"), (0, CORAL, "Impostor")]:
        b.hist(d[y == k], bins=np.linspace(0, 4, 36), color=col, alpha=0.65, label=label)
    b.axvline(t, color=INK, ls="--", label=f"Cutoff {t:.3f}")
    b.set(xlabel="Squared Euclidean distance", ylabel="Pair count", title="Distance overlap")
    b.legend(fontsize=8)

    c.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.1)
    c.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        c.text(
            j,
            i,
            str(v),
            ha="center",
            va="center",
            fontsize=18,
            color="white" if v > 0.6 * cm.max() else INK,
        )
    c.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Different", "Same"],
        yticklabels=["Different", "Same"],
        xlabel="Predicted",
        ylabel="Actual",
        title="Confusion matrix",
    )
    finish(fig, "Unseen identities   /   verification", "verification.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    pca = PCA(2, svd_solver="full")
    xy = pca.fit_transform(z)
    for k in sorted(data.groups, key=lambda k: -len(data.groups[k]))[:8]:
        pts = xy[data.groups[k]]
        ax.scatter(*pts.T, s=28, alpha=0.7, label=data.names[k].replace("_", " "))
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set(
        xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
        ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
    )
    finish(fig, "Embedding PCA   /   eight most photographed test identities", "pca.png")

    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    for j, (truth, pred, label) in enumerate(
        [
            (1, 1, "True accept"),
            (0, 0, "True reject"),
            (0, 1, "False accept"),
            (1, 0, "False reject"),
        ]
    ):
        idx = np.where((y == truth) & ((d <= t) == pred))[0]
        for ax in axes[:, j]:
            ax.set_axis_off()
        if not idx.size:
            axes[0, j].set_title(label + " · none")
            continue
        i = idx[np.argsort(d[idx])[len(idx) // 2]]
        for ax, k in zip(axes[:, j], pairs[i]):
            ax.imshow(data.images[k])
            ax.text(
                0.5,
                -0.10,
                data.names[data.labels[k]].replace("_", " "),
                ha="center",
                transform=ax.transAxes,
                fontsize=9,
            )
        axes[0, j].set_title(f"{label} · {d[i]:.3f}", color=TEAL if j < 2 else CORAL)
    finish(
        fig, f"Test pairs   /   median example in each group · cutoff {t:.3f}", "examples.png"
    )
