"""Static figures for the scorecard: metric vs. lead time and RMSE maps.

Figures are PNGs for the repo, so they use a fixed light theme. Each model keeps
the same color in every figure (color follows the model, not its rank).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from earthml.metrics.scorecard import MODEL_ORDER, ScoreResult  # noqa: E402

logger = logging.getLogger(__name__)

# Categorical slots, fixed order (validated palette, light mode).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"

UNITS = {"z500": "m² s⁻²", "t850": "K", "t2m": "K"}


def model_color(name: str) -> str:
    """Fixed color per model: known models by ``MODEL_ORDER``, others after."""
    if name in MODEL_ORDER:
        return SERIES[MODEL_ORDER.index(name)]
    return SERIES[(len(MODEL_ORDER) + sum(map(ord, name))) % len(SERIES)]


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=SURFACE, pil_kwargs={"optimize": True})
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_metric_vs_lead(
    results: Sequence[ScoreResult], metric: str, channel: str, path: Path
) -> Path:
    """Line chart of ``metric`` (``"rmse"`` or ``"acc"``) vs lead day for one channel.

    Args:
        results: One ``ScoreResult`` per model.
        metric: ``"rmse"`` or ``"acc"``.
        channel: Channel label, e.g. ``"z500"``.
        path: Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax)
    for r in sorted(
        results, key=lambda r: MODEL_ORDER.index(r.model) if r.model in MODEL_ORDER else 99
    ):
        if channel not in r.channels:
            continue
        days = r.lead_hours / 24
        values = getattr(r, metric)[:, r.channels.index(channel)]
        if np.isnan(values).all():  # e.g. climatology ACC is undefined
            continue
        color = model_color(r.model)
        ax.plot(days, values, color=color, linewidth=2, label=r.model)
        # Direct label at the line end; text stays in text ink, the dot carries identity.
        ax.plot(days[-1], values[-1], "o", color=color, markersize=5)
        ax.annotate(
            r.model,
            (days[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT_PRIMARY,
        )
    unit = "" if metric == "acc" else f" [{UNITS.get(channel, '')}]".replace(" []", "")
    ax.set_xlabel("Lead time [days]", color=TEXT_SECONDARY, fontsize=10)
    ax.set_ylabel(f"{metric.upper()}{unit}", color=TEXT_SECONDARY, fontsize=10)
    ax.set_title(
        f"{channel.upper()} — {metric.upper()}", color=TEXT_PRIMARY, fontsize=11, loc="left"
    )
    ax.set_xlim(left=0)
    ax.margins(x=0.12)
    if metric == "acc":
        ax.axhline(0.6, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
        ax.annotate(
            "ACC 0.6",
            (0, 0.6),
            xytext=(2, 3),
            textcoords="offset points",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT_PRIMARY, loc="best")
    fig.tight_layout()
    return _save(fig, path)


def plot_error_map(
    error: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    title: str,
    path: Path,
    units: str = "",
) -> Path:
    """Map of a non-negative error field (e.g. pointwise RMSE) on the lat-lon grid.

    Args:
        error: ``(lat, lon)``.
        lat: ``(lat,)`` degrees.
        lon: ``(lon,)`` degrees.
        title: Figure title.
        path: Output PNG path.
        units: Colorbar label.
    """
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.patch.set_facecolor(SURFACE)
    mesh = ax.pcolormesh(lon, lat, error, cmap="Blues", shading="nearest", vmin=0)
    ax.set_aspect("equal")
    ax.set_xlim(lon.min(), lon.max())
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Longitude [°E]", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("Latitude [°N]", color=TEXT_SECONDARY, fontsize=9)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(units, color=TEXT_SECONDARY, fontsize=9)
    cbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    return _save(fig, path)
