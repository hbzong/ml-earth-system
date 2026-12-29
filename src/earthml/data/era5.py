"""WeatherBench 2 ERA5 (5.625°, 64×32, 6-hourly) loader.

Reads the public WeatherBench 2 zarr store lazily from Google Cloud Storage
(anonymous access), selects a configurable list of variables/pressure levels,
stacks them into a single ``channel`` dimension and optionally caches the
subset locally as zarr under ``$EARTHML_DATA_DIR`` (default ``./data/``).

Conventions used throughout ``earthml``:

* A *field array* is an ``xr.DataArray`` with dims ``(time, channel, lat, lon)``,
  latitude ascending, in physical units.
* Normalization statistics are per channel, computed on the training split only.
* Climatology is indexed by ``(dayofyear, hour)`` and computed on the training split.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

WB2_ERA5_64x32 = (
    "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
)
TIME_STEP = np.timedelta64(6, "h")
DEFAULT_SPLITS: dict[str, tuple[str, str]] = {
    "train": ("1979-01-01", "2015-12-31T18"),
    "val": ("2016-01-01", "2017-12-31T18"),
    "test": ("2018-01-01", "2018-12-31T18"),
}


@dataclass(frozen=True)
class VariableSpec:
    """One input/output channel.

    Attributes:
        name: Variable name in the zarr store, e.g. ``"geopotential"``.
        level: Pressure level in hPa, or ``None`` for single-level variables.
        short: Short channel label, e.g. ``"z500"``.
    """

    name: str
    level: int | None = None
    short: str | None = None

    @property
    def label(self) -> str:
        if self.short:
            return self.short
        return self.name if self.level is None else f"{self.name}_{self.level}"


def parse_variables(entries: Sequence[dict[str, Any]]) -> list[VariableSpec]:
    """Build ``VariableSpec`` objects from config dicts ``{name, level?, short?}``."""
    return [VariableSpec(e["name"], e.get("level"), e.get("short")) for e in entries]


def data_dir() -> Path:
    """Local cache directory from ``$EARTHML_DATA_DIR`` (default ``./data``)."""
    return Path(os.environ.get("EARTHML_DATA_DIR", "./data")).expanduser()


def _variables_key(variables: Sequence[VariableSpec]) -> str:
    text = ",".join(f"{v.name}@{v.level}" for v in variables)
    return hashlib.sha1(text.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def open_store(path: str = WB2_ERA5_64x32) -> xr.Dataset:
    """Open the ERA5 zarr store lazily (no data is read).

    ``gs://`` paths are opened anonymously through ``gcsfs``.
    """
    storage_options = {"token": "anon"} if path.startswith("gs://") else None
    logger.info("Opening zarr store %s", path)
    return xr.open_zarr(path, storage_options=storage_options, chunks=None)


def stack_variables(ds: xr.Dataset, variables: Sequence[VariableSpec]) -> xr.DataArray:
    """Select variables/levels and stack them along a new ``channel`` dimension.

    Args:
        ds: Dataset with dims ``time, latitude|lat, longitude|lon[, level]``.
        variables: Channels to extract, in order.

    Returns:
        DataArray ``(time, channel, lat, lon)`` with latitude ascending and a
        ``channel`` coordinate holding the variable labels.
    """
    rename = {k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in ds.dims}
    ds = ds.rename(rename)
    arrays = []
    for spec in variables:
        da = ds[spec.name]
        if spec.level is not None:
            da = da.sel(level=spec.level)
        if "level" in da.coords:
            da = da.drop_vars("level")
        arrays.append(da.transpose("time", "lat", "lon"))
    out = xr.concat(arrays, dim="channel")
    out = out.assign_coords(channel=[v.label for v in variables])
    out = out.transpose("time", "channel", "lat", "lon").sortby("lat")
    out.name = "fields"
    return out


def load_fields(
    variables: Sequence[VariableSpec],
    start: str,
    end: str,
    store: str = WB2_ERA5_64x32,
    cache: bool = True,
) -> xr.DataArray:
    """Load a time slice of the selected channels into memory (float32).

    If ``cache`` is true the slice is stored as local zarr in :func:`data_dir`
    and reused on later calls.

    Args:
        variables: Channels to load.
        start, end: Inclusive time bounds (ISO strings).
        store: Zarr store path or URL.
        cache: Read/write the local zarr cache.

    Returns:
        DataArray ``(time, channel, lat, lon)``, float32, in memory.
    """
    cache_path = data_dir() / f"era5_64x32_{_variables_key(variables)}_{start}_{end}.zarr".replace(
        ":", ""
    )
    da = _read_cache(cache_path) if cache else None
    if da is None:
        ds = open_store(store)
        da = stack_variables(ds, variables).sel(time=slice(start, end))
        logger.info("Downloading %s (%.1f MB)...", dict(da.sizes), da.nbytes / 1e6)
        da = da.astype(np.float32).load()
        if cache:
            _write_cache(da, cache_path)
    check_time_axis(da)
    return da


def _read_cache(
    cache_path: Path,
    name: str = "fields",
    coords: Sequence[str] = ("time", "channel", "lat", "lon"),
) -> xr.DataArray | None:
    """Load cached array ``name``, or return ``None`` if it is missing or incomplete.

    An incomplete cache (e.g. from an interrupted write) lacks some of ``coords``
    (or has a non-datetime ``time``); it is deleted so the caller rebuilds it.
    """
    if not cache_path.exists():
        return None
    try:
        da = xr.open_zarr(cache_path, consolidated=None)[name]
        ok = all(c in da.coords for c in coords) and (
            "time" not in coords or np.issubdtype(da["time"].dtype, np.datetime64)
        )
    except (OSError, KeyError, ValueError) as err:
        logger.warning("Could not read cache %s (%s)", cache_path, err)
        ok = False
    if not ok:
        logger.warning("Cache %s is incomplete; deleting and rebuilding", cache_path)
        shutil.rmtree(cache_path)
        return None
    logger.info("Loading cached %s from %s", name, cache_path)
    return da.load()


def _write_cache(da: xr.DataArray, cache_path: Path) -> None:
    """Write ``da`` (which must be named) to ``cache_path`` atomically (temp dir, then rename)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.name + ".tmp")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    # Drop encoding inherited from the source store (zarr v2 numcodecs compressors),
    # which zarr v3 rejects; the cache uses zarr's defaults instead.
    ds = da.to_dataset()
    for var in ds.variables.values():
        var.encoding = {}
    ds.to_zarr(tmp_path, mode="w")
    tmp_path.rename(cache_path)
    logger.info("Cached %s to %s", da.name, cache_path)


def check_time_axis(da: xr.DataArray, step: np.timedelta64 = TIME_STEP) -> None:
    """Raise if the time axis is not uniformly spaced at ``step``."""
    if da.sizes["time"] < 2:
        return
    diffs = np.diff(da["time"].values)
    if not np.all(diffs == step):
        raise ValueError(f"Time axis is not uniform at {step}; found steps {np.unique(diffs)}")


def load_split(
    variables: Sequence[VariableSpec],
    split: str,
    splits: dict[str, Sequence[str]] | None = None,
    extra_steps: int = 0,
    **kwargs: Any,
) -> xr.DataArray:
    """Load one named split (``train``/``val``/``test``).

    Args:
        variables: Channels to load.
        split: Split name.
        splits: Mapping split -> (start, end). Defaults to ``DEFAULT_SPLITS``.
        extra_steps: Extra 6 h steps loaded past the split end, e.g. so that
            forecasts initialised near the end of the test year can be verified.
        **kwargs: Passed to :func:`load_fields`.
    """
    splits = splits or DEFAULT_SPLITS
    start, end = splits[split]
    if extra_steps:
        end_ts = np.datetime64(end) + extra_steps * TIME_STEP
        end = str(end_ts.astype("datetime64[h]"))
    return load_fields(variables, start, end, **kwargs)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


@dataclass
class NormStats:
    """Per-channel mean and standard deviation.

    Attributes:
        channels: Channel labels.
        mean, std: Arrays of shape ``(channel,)``.
    """

    channels: list[str]
    mean: np.ndarray
    std: np.ndarray

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """``x: (..., channel, lat, lon)`` physical -> normalized."""
        return (x - self.mean[:, None, None]) / self.std[:, None, None]

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        """``x: (..., channel, lat, lon)`` normalized -> physical."""
        return x * self.std[:, None, None] + self.mean[:, None, None]

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            c: {"mean": float(m), "std": float(s)}
            for c, m, s in zip(self.channels, self.mean, self.std, strict=True)
        }
        path.write_text(json.dumps(payload, indent=2))

    @classmethod
    def from_json(cls, path: Path) -> NormStats:
        payload = json.loads(path.read_text())
        channels = list(payload)
        return cls(
            channels=channels,
            mean=np.array([payload[c]["mean"] for c in channels], dtype=np.float32),
            std=np.array([payload[c]["std"] for c in channels], dtype=np.float32),
        )


def compute_norm_stats(train: xr.DataArray) -> NormStats:
    """Per-channel mean/std over ``(time, lat, lon)`` of the training split."""
    mean = train.mean(("time", "lat", "lon")).values.astype(np.float32)
    std = train.std(("time", "lat", "lon")).values.astype(np.float32)
    return NormStats(channels=[str(c) for c in train["channel"].values], mean=mean, std=std)


def load_or_compute_norm_stats(
    variables: Sequence[VariableSpec],
    splits: dict[str, Sequence[str]] | None = None,
    **kwargs: Any,
) -> NormStats:
    """Return cached normalization stats, computing them from the train split if needed."""
    path = data_dir() / f"norm_stats_{_variables_key(variables)}.json"
    if path.exists():
        return NormStats.from_json(path)
    stats = compute_norm_stats(load_split(variables, "train", splits, **kwargs))
    stats.to_json(path)
    logger.info("Saved normalization stats to %s", path)
    return stats


# ---------------------------------------------------------------------------
# Climatology
# ---------------------------------------------------------------------------


def compute_climatology(da: xr.DataArray) -> xr.DataArray:
    """Mean field per (day-of-year, hour-of-day).

    Note: day-of-year is used as-is, so dates after 28 Feb are shifted by one
    day in leap years, and day 366 is estimated from leap years only.

    Args:
        da: ``(time, channel, lat, lon)``, typically the training split.

    Returns:
        ``(dayofyear, hour, channel, lat, lon)``.
    """
    doy = da["time"].dt.dayofyear
    hour = da["time"].dt.hour
    key = (doy * 24 + hour).rename("doy_hour")
    clim = da.groupby(key).mean("time")
    keys = clim["doy_hour"].values
    clim = clim.assign_coords(
        dayofyear=("doy_hour", keys // 24), hour=("doy_hour", keys % 24)
    ).set_index(doy_hour=["dayofyear", "hour"])
    return clim.unstack("doy_hour").transpose("dayofyear", "hour", "channel", "lat", "lon")


def climatology_at(clim: xr.DataArray, times: np.ndarray) -> np.ndarray:
    """Look up climatology at given valid times.

    Args:
        clim: ``(dayofyear, hour, channel, lat, lon)`` from :func:`compute_climatology`.
        times: ``(n,)`` datetime64 valid times.

    Returns:
        ``(n, channel, lat, lon)`` array.
    """
    t = xr.DataArray(np.asarray(times, dtype="datetime64[ns]"), dims="time")
    out = clim.sel(dayofyear=t.dt.dayofyear, hour=t.dt.hour)
    return out.transpose("time", "channel", "lat", "lon").values


def load_or_compute_climatology(
    variables: Sequence[VariableSpec],
    splits: dict[str, Sequence[str]] | None = None,
    **kwargs: Any,
) -> xr.DataArray:
    """Return cached training-period climatology, computing it if needed."""
    path = data_dir() / f"climatology_{_variables_key(variables)}.zarr"
    clim = _read_cache(path, "climatology", ("dayofyear", "hour", "channel", "lat", "lon"))
    if clim is not None:
        return clim
    clim = compute_climatology(load_split(variables, "train", splits, **kwargs))
    clim.name = "climatology"
    _write_cache(clim, path)
    return clim


# ---------------------------------------------------------------------------
# PyTorch dataset
# ---------------------------------------------------------------------------


class ERA5Dataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding windows of (history inputs, future targets) over a contiguous series.

    Sample ``i`` uses input times ``t0-history+1 .. t0`` and target times
    ``t0+1 .. t0+rollout_steps`` where ``t0 = (history-1) + i*stride``.

    Args:
        data: Normalized fields ``(time, channel, lat, lon)``, float32, contiguous 6 h steps.
        history: Number of input time steps.
        rollout_steps: Number of target time steps.
        stride: Step between consecutive samples (in 6 h steps).

    Returns (per item):
        x: ``(history, channel, lat, lon)``
        y: ``(rollout_steps, channel, lat, lon)``
    """

    def __init__(
        self, data: np.ndarray, history: int = 1, rollout_steps: int = 1, stride: int = 1
    ) -> None:
        if data.ndim != 4:
            raise ValueError(f"expected (time, channel, lat, lon), got shape {data.shape}")
        self.data = np.ascontiguousarray(data, dtype=np.float32)
        self.history = history
        self.rollout_steps = rollout_steps
        self.stride = stride
        span = history + rollout_steps
        self._n = max(0, (len(data) - span) // stride + 1)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= i < self._n:
            raise IndexError(i)
        t0 = self.history - 1 + i * self.stride
        x = self.data[t0 - self.history + 1 : t0 + 1]
        y = self.data[t0 + 1 : t0 + 1 + self.rollout_steps]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())
