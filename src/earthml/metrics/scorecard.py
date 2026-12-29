"""Score forecasters over many initialisations and render the markdown scorecard.

Scores are accumulated batch by batch so all lead times can be verified
without holding every forecast in memory. Per-model results are saved as small
JSON files so models evaluated in separate runs end up in one scorecard.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr

from earthml.data.era5 import TIME_STEP, climatology_at
from earthml.metrics.deterministic import acc_per_time, mse_per_time
from earthml.models.baselines import Forecaster, time_indices

logger = logging.getLogger(__name__)

MODEL_ORDER = ["persistence", "climatology", "unet", "gnn"]
STEPS_PER_DAY = 4


@dataclass
class ScoreResult:
    """Scores of one model for every lead step.

    Attributes:
        model: Model name.
        channels: Channel labels, length ``C``.
        lead_hours: ``(n_steps,)`` lead times in hours.
        rmse: ``(n_steps, C)`` latitude-weighted RMSE.
        acc: ``(n_steps, C)`` latitude-weighted ACC.
        n_init: Number of initialisations averaged over.
        maps: Lead step (1-based) -> ``(C, lat, lon)`` pointwise RMSE. Not saved to JSON.
    """

    model: str
    channels: list[str]
    lead_hours: np.ndarray
    rmse: np.ndarray
    acc: np.ndarray
    n_init: int
    maps: dict[int, np.ndarray] = field(default_factory=dict)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "channels": self.channels,
            "lead_hours": self.lead_hours.tolist(),
            "rmse": np.round(self.rmse, 6).tolist(),
            "acc": np.round(self.acc, 6).tolist(),
            "n_init": self.n_init,
        }
        path.write_text(json.dumps(payload, indent=1))

    @classmethod
    def from_json(cls, path: Path) -> ScoreResult:
        p = json.loads(path.read_text())
        return cls(
            model=p["model"],
            channels=p["channels"],
            lead_hours=np.asarray(p["lead_hours"]),
            rmse=np.asarray(p["rmse"]),
            acc=np.asarray(p["acc"]),
            n_init=p["n_init"],
        )


def select_init_times(
    truth: xr.DataArray, start: str, end: str, stride_steps: int, n_steps: int
) -> np.ndarray:
    """Init times in ``[start, end]`` every ``stride_steps`` whose verification exists in ``truth``.

    Returns:
        ``(n_init,)`` datetime64[ns].
    """
    times = truth["time"].sel(time=slice(start, end)).values[::stride_steps]
    last_valid = truth["time"].values[-1]
    keep = times + n_steps * TIME_STEP <= last_valid
    if not keep.all():
        logger.warning("Dropping %d init times without verifying data", (~keep).sum())
    return times[keep]


def score_forecaster(
    forecaster: Forecaster,
    truth: xr.DataArray,
    climatology: xr.DataArray,
    init_times: np.ndarray,
    n_steps: int,
    batch_size: int = 64,
    map_lead_steps: Sequence[int] = (),
) -> ScoreResult:
    """Verify a forecaster against ERA5 for lead steps ``1..n_steps``.

    Args:
        forecaster: Object following the ``Forecaster`` protocol.
        truth: ``(time, channel, lat, lon)`` covering all valid times.
        climatology: ``(dayofyear, hour, channel, lat, lon)`` for ACC anomalies.
        init_times: ``(n_init,)`` datetime64.
        n_steps: Number of 6 h lead steps.
        batch_size: Init times per forecast call.
        map_lead_steps: 1-based lead steps for which to keep pointwise RMSE maps.

    Returns:
        ``ScoreResult`` with ``rmse``/``acc`` of shape ``(n_steps, channel)``.
    """
    lat = truth["lat"].values
    values = truth.values
    n_ch = truth.sizes["channel"]
    leads = np.arange(1, n_steps + 1) * TIME_STEP
    mse_sum = np.zeros((n_steps, n_ch))
    acc_sum = np.zeros((n_steps, n_ch))
    map_sum = {s: np.zeros((n_ch, truth.sizes["lat"], truth.sizes["lon"])) for s in map_lead_steps}
    init_times = np.asarray(init_times, dtype="datetime64[ns]")

    for b in range(0, len(init_times), batch_size):
        inits = init_times[b : b + batch_size]
        fc = forecaster.forecast(inits, n_steps)  # (n, S, C, H, W)
        valid = (inits[:, None] + leads[None, :]).ravel()
        obs = values[time_indices(truth, valid)].reshape(fc.shape)
        clim = climatology_at(climatology, valid).reshape(fc.shape)
        mse_sum += mse_per_time(fc, obs, lat).sum(axis=0)
        acc_sum += acc_per_time(fc, obs, clim, lat).sum(axis=0)
        for s in map_lead_steps:
            map_sum[s] += ((fc[:, s - 1] - obs[:, s - 1]) ** 2).sum(axis=0)
        logger.debug("%s: scored %d/%d inits", forecaster.name, b + len(inits), len(init_times))

    n = len(init_times)
    return ScoreResult(
        model=forecaster.name,
        channels=[str(c) for c in truth["channel"].values],
        lead_hours=(leads / np.timedelta64(1, "h")).astype(int),
        rmse=np.sqrt(mse_sum / n),
        acc=acc_sum / n,
        n_init=n,
        maps={s: np.sqrt(m / n) for s, m in map_sum.items()},
    )


def git_commit() -> str:
    """Short commit hash of HEAD, suffixed ``-dirty`` if the tree has changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sort_key(result: ScoreResult) -> tuple[int, str]:
    name = result.model
    return (MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER), name)


def format_rmse(value: float) -> str:
    """Fixed decimals scaled to magnitude: ``1035``, ``12.3``, ``2.70``."""
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _format_cell(metric: str, value: float) -> str:
    if np.isnan(value):
        return "n/a"
    return format_rmse(value) if metric == "rmse" else f"{value:.3f}"


def render_scorecard(
    results: Sequence[ScoreResult],
    lead_days: Sequence[int] = (1, 3, 5, 7, 10),
    commit: str | None = None,
    date: str | None = None,
) -> str:
    """Markdown scorecard: per variable, an RMSE table and an ACC table.

    Rows are models, columns are lead days. Missing leads show as ``–``;
    undefined scores (NaN, e.g. climatology ACC) show as ``n/a``.
    """
    results = sorted(results, key=_sort_key)
    date = date or dt.date.today().isoformat()
    commit = commit or git_commit()
    lines = [
        "# Phase 1 scorecard — ERA5 5.625°, test year 2018",
        "",
        f"Generated {date} at commit `{commit}`.",
        "",
        "Latitude-weighted RMSE and ACC (WeatherBench 2 definitions); ACC anomalies are",
        "relative to the 1979–2015 day-of-year × hour-of-day climatology.",
        "",
    ]
    if not results:
        return "\n".join([*lines, "_No results yet._", ""])
    channels = results[0].channels
    header = "| model | " + " | ".join(f"day {d}" for d in lead_days) + " |"
    sep = "|---|" + "---:|" * len(lead_days)
    for ch in channels:
        lines.append(f"## {ch}")
        for metric in ("rmse", "acc"):
            lines += ["", f"**{metric.upper()}**", "", header, sep]
            for r in results:
                cells = []
                for d in lead_days:
                    hours = d * 24
                    if ch in r.channels and hours in r.lead_hours:
                        val = getattr(r, metric)[
                            list(r.lead_hours).index(hours), r.channels.index(ch)
                        ]
                        cells.append(_format_cell(metric, val))
                    else:
                        cells.append("–")
                lines.append(f"| {r.model} | " + " | ".join(cells) + " |")
        lines.append("")
    n_init = ", ".join(f"{r.model}: {r.n_init}" for r in results)
    lines += [f"Initialisations per model — {n_init}.", ""]
    if any(np.isnan(r.acc).all() for r in results):
        lines += [
            "`n/a`: ACC is undefined for a forecast with zero anomaly everywhere"
            " (the climatology baseline).",
            "",
        ]
    return "\n".join(lines)
