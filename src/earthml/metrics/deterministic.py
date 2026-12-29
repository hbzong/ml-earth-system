"""Latitude-weighted deterministic verification metrics (WeatherBench 2 definitions).

All functions take NumPy arrays whose last two axes are ``(lat, lon)`` and
whose first axis is ``time`` (forecast initialisations for a fixed lead time).

Definitions:

* Latitude weights: ``w = cos(lat) / mean(cos(lat))`` (mean 1 over latitudes).
* RMSE: ``sqrt( mean_time( weighted_mean_space( (f - o)^2 ) ) )``.
* ACC: for each time,
  ``sum(w f' o') / sqrt(sum(w f'^2) * sum(w o'^2))`` with anomalies
  ``f' = f - c``, ``o' = o - c`` relative to climatology ``c``; then averaged
  over time. ACC is undefined (NaN) when either anomaly is zero everywhere,
  e.g. for the climatology forecast itself.
"""

from __future__ import annotations

import numpy as np


def latitude_weights(lat: np.ndarray) -> np.ndarray:
    """Area weights normalised to mean 1.

    Args:
        lat: ``(lat,)`` latitudes in degrees.

    Returns:
        ``(lat,)`` weights ``cos(lat) / mean(cos(lat))``.
    """
    w = np.cos(np.deg2rad(np.asarray(lat, dtype=np.float64)))
    return w / w.mean()


def weighted_spatial_mean(x: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Latitude-weighted mean over the last two axes.

    Args:
        x: ``(..., lat, lon)``.
        lat: ``(lat,)`` latitudes in degrees.

    Returns:
        ``(...)``.
    """
    w = latitude_weights(lat)
    if x.shape[-2] != w.shape[0]:
        raise ValueError(f"lat axis has length {x.shape[-2]}, but {w.shape[0]} latitudes given")
    return (x * w[:, None]).mean(axis=(-2, -1))


def mse_per_time(forecast: np.ndarray, truth: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Latitude-weighted spatial MSE for each sample.

    Args:
        forecast, truth: ``(time, ..., lat, lon)``.
        lat: ``(lat,)``.

    Returns:
        ``(time, ...)``.
    """
    _check_shapes(forecast, truth)
    return weighted_spatial_mean((forecast - truth) ** 2, lat)


def rmse(forecast: np.ndarray, truth: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Latitude-weighted RMSE: spatial mean, then time mean, then square root.

    Args:
        forecast, truth: ``(time, ..., lat, lon)``.
        lat: ``(lat,)``.

    Returns:
        ``(...)``, e.g. ``(channel,)`` for inputs ``(time, channel, lat, lon)``.
    """
    return np.sqrt(mse_per_time(forecast, truth, lat).mean(axis=0))


def acc_per_time(
    forecast: np.ndarray, truth: np.ndarray, climatology: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """Latitude-weighted anomaly correlation for each sample.

    Args:
        forecast, truth, climatology: ``(time, ..., lat, lon)``; climatology is
            evaluated at each sample's valid time.
        lat: ``(lat,)``.

    Returns:
        ``(time, ...)``; NaN where a forecast or observed anomaly is zero everywhere.
    """
    _check_shapes(forecast, truth)
    _check_shapes(forecast, climatology)
    fa = forecast - climatology
    oa = truth - climatology
    num = weighted_spatial_mean(fa * oa, lat)
    den = np.sqrt(weighted_spatial_mean(fa**2, lat) * weighted_spatial_mean(oa**2, lat))
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def acc(
    forecast: np.ndarray, truth: np.ndarray, climatology: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """Latitude-weighted ACC averaged over time.

    Args:
        forecast, truth, climatology: ``(time, ..., lat, lon)``.
        lat: ``(lat,)``.

    Returns:
        ``(...)``.
    """
    return acc_per_time(forecast, truth, climatology, lat).mean(axis=0)


def rmse_map(forecast: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Pointwise RMSE over time (no spatial averaging), for error maps.

    Args:
        forecast, truth: ``(time, ..., lat, lon)``.

    Returns:
        ``(..., lat, lon)``.
    """
    _check_shapes(forecast, truth)
    return np.sqrt(((forecast - truth) ** 2).mean(axis=0))


def _check_shapes(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
