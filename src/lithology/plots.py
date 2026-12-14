"""Well-log plot: the curves a geologist reads, next to true and predicted lithology columns."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from lithology.labels import COLORS, N_CLASSES, NAMES  # noqa: E402

CMAP = ListedColormap(COLORS)


def _lithology_track(ax, depth, classes, title):
    ax.imshow(
        np.asarray(classes)[:, None],
        aspect="auto",
        cmap=CMAP,
        vmin=-0.5,
        vmax=N_CLASSES - 0.5,
        extent=(0, 1, depth.max(), depth.min()),
        interpolation="nearest",
    )
    ax.set_xticks([])
    ax.set_title(title, fontsize=9)


def plot_well(df, predicted, truth=None, title: str = "", out: str | Path | None = None):
    """Plot GR, density/neutron, resistivity and sonic tracks with lithology columns.

    `df` needs DEPTH_MD and any of GR, RHOB, NPHI, RDEP, DTC, sorted by depth.
    """
    depth = df["DEPTH_MD"].to_numpy()
    n_tracks = 4 + (truth is not None) + 1
    fig, axes = plt.subplots(1, n_tracks, figsize=(2.0 * n_tracks + 1.5, 9), sharey=True)
    fig.suptitle(title, fontsize=11)

    def curve(ax, name, color, xlabel, log=False):
        if name in df and df[name].notna().any():
            ax.plot(df[name], depth, color=color, linewidth=0.6)
            if log:
                ax.set_xscale("log")
        ax.set_title(xlabel, fontsize=9)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)

    curve(axes[0], "GR", "#1e8449", "GR (API)")
    curve(axes[1], "RHOB", "#c0392b", "RHOB (g/cc)")
    if "NPHI" in df and df["NPHI"].notna().any():
        twin = axes[1].twiny()
        twin.plot(df["NPHI"], depth, color="#2e86c1", linewidth=0.6)
        twin.invert_xaxis()
        twin.tick_params(labelsize=7, colors="#2e86c1")
        axes[1].set_title("RHOB (red) / NPHI (blue)", fontsize=9)
    curve(axes[2], "RDEP", "#7d3c98", "RDEP (ohm.m)", log=True)
    curve(axes[3], "DTC", "#ca6f1e", "DTC (us/ft)")

    i = 4
    if truth is not None:
        _lithology_track(axes[i], depth, truth, "Interpreted")
        i += 1
    _lithology_track(axes[i], depth, predicted, "Predicted")

    axes[0].set_ylim(depth.max(), depth.min())
    axes[0].set_ylabel("Measured depth (m)")
    present = sorted(set(np.asarray(predicted).tolist()) | set([] if truth is None else np.asarray(truth).tolist()))
    handles = [Patch(facecolor=COLORS[c], edgecolor="black", label=NAMES[c]) for c in present]
    fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    if out is not None:
        fig.savefig(out, dpi=110)
        plt.close(fig)
    return fig


def plot_confusion(cm: np.ndarray, out: str | Path, title: str = "") -> None:
    """Row-normalised confusion matrix (each row sums to 1) for classes present in the truth."""
    rows = np.flatnonzero(cm.sum(axis=1) > 0)
    norm = cm[rows][:, rows] / cm[rows].sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = [NAMES[r] for r in rows]
    ax.set_xticks(range(len(rows)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), labels, fontsize=8)
    for (r, c), v in np.ndenumerate(norm):
        if v >= 0.01:
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Interpreted by geologists")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
