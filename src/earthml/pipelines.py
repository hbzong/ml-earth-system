"""End-to-end entry points used by the thin project scripts.

* :func:`run_evaluation` — score forecasters, write per-model JSON, figures and
  the markdown scorecard.
* :func:`run_training` — build datasets/model and run the ``Trainer``.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from earthml.data.era5 import (
    TIME_STEP,
    ERA5Dataset,
    load_or_compute_climatology,
    load_or_compute_norm_stats,
    load_split,
    parse_variables,
)
from earthml.metrics.deterministic import latitude_weights
from earthml.metrics.scorecard import (
    STEPS_PER_DAY,
    ScoreResult,
    render_scorecard,
    score_forecaster,
    select_init_times,
)
from earthml.models import build_model
from earthml.models.baselines import Climatology, Forecaster, Persistence
from earthml.training.trainer import Trainer, TrainerConfig, resolve_device, set_seed
from earthml.viz.plots import UNITS, plot_error_map, plot_metric_vs_lead

logger = logging.getLogger(__name__)


def _data_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    data = cfg["data"]
    return {"store": data["store"], "cache": data.get("cache", True)}


def run_evaluation(cfg: dict[str, Any]) -> Path:
    """Evaluate the models listed in ``cfg["evaluate"]["models"]``.

    Model entries are either ``"persistence"``/``"climatology"`` or
    ``{name, checkpoint}`` for trained networks.

    Returns:
        Path of the written scorecard.
    """
    set_seed(cfg.get("seed", 0))
    ev = cfg["evaluate"]
    variables = parse_variables(cfg["data"]["variables"])
    splits = cfg["data"]["splits"]
    n_steps = ev["max_lead_steps"]
    results_dir: Path = cfg["output"]["results_dir"]
    figures_dir = results_dir / "figures"

    truth = load_split(variables, ev["split"], splits, extra_steps=n_steps, **_data_kwargs(cfg))
    clim = load_or_compute_climatology(variables, splits, **_data_kwargs(cfg))

    forecasters: list[Forecaster] = []
    for entry in ev["models"]:
        name = entry if isinstance(entry, str) else entry["name"]
        if name == "persistence":
            forecasters.append(Persistence(truth))
        elif name == "climatology":
            forecasters.append(Climatology(clim))
        else:
            from earthml.training.inference import NeuralForecaster

            forecasters.append(
                NeuralForecaster.from_checkpoint(
                    name, entry["checkpoint"], truth, ev.get("device", "auto")
                )
            )

    max_history = max(getattr(f, "history", 1) for f in forecasters)
    start, end = splits[ev["split"]]
    start = str(np.datetime64(start) + (max_history - 1) * TIME_STEP)
    init_times = select_init_times(truth, start, end, ev["init_stride_steps"], n_steps)
    map_steps = [d * STEPS_PER_DAY for d in ev.get("map_lead_days", [])]
    logger.info("Scoring %d init times, %d lead steps", len(init_times), n_steps)

    lat, lon = truth["lat"].values, truth["lon"].values
    for f in forecasters:
        result = score_forecaster(
            f, truth, clim, init_times, n_steps, ev.get("batch_size", 32), map_steps
        )
        result.to_json(results_dir / "metrics" / f"{f.name}.json")
        for step, maps in result.maps.items():
            for c, ch in enumerate(result.channels):
                plot_error_map(
                    maps[c],
                    lat,
                    lon,
                    f"{f.name} — {ch.upper()} RMSE, day {step // STEPS_PER_DAY}",
                    figures_dir / f"map_rmse_{f.name}_{ch}_day{step // STEPS_PER_DAY}.png",
                    units=UNITS.get(ch, ""),
                )

    # Scorecard and curves from every model scored so far (possibly in other runs).
    all_results = [
        ScoreResult.from_json(p) for p in sorted((results_dir / "metrics").glob("*.json"))
    ]
    for ch in all_results[0].channels:
        for metric in ("rmse", "acc"):
            plot_metric_vs_lead(all_results, metric, ch, figures_dir / f"{metric}_{ch}.png")
    scorecard = results_dir / "scorecard.md"
    scorecard.write_text(render_scorecard(all_results, ev.get("table_lead_days", (1, 3, 5, 7, 10))))
    logger.info("Wrote %s", scorecard)
    return scorecard


def run_training(cfg: dict[str, Any], resume: bool = False) -> Path:
    """Train the model in ``cfg["model"]`` with the rollout loss.

    Returns:
        Checkpoint directory.
    """
    set_seed(cfg.get("seed", 0))
    tr = cfg["training"]
    variables = parse_variables(cfg["data"]["variables"])
    splits = cfg["data"]["splits"]
    stats = load_or_compute_norm_stats(variables, splits, **_data_kwargs(cfg))

    train = load_split(variables, "train", splits, **_data_kwargs(cfg))
    val = load_split(variables, "val", splits, **_data_kwargs(cfg))

    model_cfg = dict(cfg["model"])
    model_name = model_cfg.pop("name")
    history = model_cfg["history"]
    model_kwargs: dict[str, Any] = {"n_channels": len(variables), **model_cfg}
    if model_name == "gnn":
        model_kwargs["lat"] = train["lat"].values.tolist()
        model_kwargs["lon"] = train["lon"].values.tolist()

    def make_loader(da: Any, shuffle: bool) -> DataLoader:
        ds = ERA5Dataset(
            stats.normalize(da.values),
            history=history,
            rollout_steps=tr["rollout_steps"],
            stride=tr.get("sample_stride", 1),
        )
        return DataLoader(
            ds,
            batch_size=tr["batch_size"],
            shuffle=shuffle,
            num_workers=tr.get("num_workers", 0),
            drop_last=shuffle,
        )

    device = resolve_device(tr.get("device", "auto"))
    lat_w = torch.tensor(latitude_weights(train["lat"].values), dtype=torch.float32, device=device)

    from earthml.training.rollout import rollout_loss

    step_fn = functools.partial(rollout_loss, lat_weights=lat_w, n_steps=tr["rollout_steps"])
    model = build_model(model_name, **model_kwargs)
    trainer = Trainer(
        model,
        step_fn,
        make_loader(train, shuffle=True),
        make_loader(val, shuffle=False),
        TrainerConfig(
            checkpoint_dir=tr["checkpoint_dir"],
            epochs=tr["epochs"],
            lr=tr["lr"],
            weight_decay=tr.get("weight_decay", 0.0),
            grad_clip=tr.get("grad_clip"),
            scheduler=tr.get("scheduler", "cosine"),
            log_every=tr.get("log_every", 50),
            device=str(device),
        ),
        extra_state={
            "model_name": model_name,
            "model_kwargs": model_kwargs,
            "norm_channels": stats.channels,
            "norm_mean": stats.mean.tolist(),
            "norm_std": stats.std.tolist(),
            "config_path": str(cfg.get("_config_path", "")),
        },
    )
    trainer.fit(resume=resume)
    return tr["checkpoint_dir"]
