"""Reference forecasts: persistence and climatology.

Every forecaster in ``earthml`` follows the :class:`Forecaster` protocol: given
initialisation times it returns forecasts in physical units for lead times
``1..n_steps`` (6 h steps).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import xarray as xr

from earthml.data.era5 import TIME_STEP, climatology_at


class Forecaster(Protocol):
    """Interface used by :func:`earthml.metrics.scorecard.score_forecaster`."""

    name: str

    def forecast(self, init_times: np.ndarray, n_steps: int) -> np.ndarray:
        """Forecast from each init time.

        Args:
            init_times: ``(n_init,)`` datetime64.
            n_steps: Number of 6 h lead steps.

        Returns:
            ``(n_init, n_steps, channel, lat, lon)`` in physical units.
        """
        ...


def time_indices(da: xr.DataArray, times: np.ndarray) -> np.ndarray:
    """Integer positions of ``times`` along ``da.time``; raises if any are missing."""
    idx = da.indexes["time"].get_indexer(np.asarray(times, dtype="datetime64[ns]"))
    if (idx < 0).any():
        missing = np.asarray(times)[idx < 0]
        raise KeyError(f"{len(missing)} times not in data, e.g. {missing[:3]}")
    return idx


class Persistence:
    """Forecast = state at initialisation time, for every lead.

    Args:
        fields: ``(time, channel, lat, lon)`` covering all init times.
    """

    name = "persistence"

    def __init__(self, fields: xr.DataArray) -> None:
        self.fields = fields
        self._values = fields.values

    def forecast(self, init_times: np.ndarray, n_steps: int) -> np.ndarray:
        x0 = self._values[time_indices(self.fields, init_times)]  # (n, C, H, W)
        return np.repeat(x0[:, None], n_steps, axis=1)


class Climatology:
    """Forecast = training-period climatology at the valid time.

    Args:
        climatology: ``(dayofyear, hour, channel, lat, lon)`` from
            :func:`earthml.data.era5.compute_climatology`.
    """

    name = "climatology"

    def __init__(self, climatology: xr.DataArray) -> None:
        self.climatology = climatology

    def forecast(self, init_times: np.ndarray, n_steps: int) -> np.ndarray:
        init_times = np.asarray(init_times, dtype="datetime64[ns]")
        leads = np.arange(1, n_steps + 1) * TIME_STEP
        valid = (init_times[:, None] + leads[None, :]).ravel()
        out = climatology_at(self.climatology, valid)  # (n*steps, C, H, W)
        return out.reshape(len(init_times), n_steps, *out.shape[1:])
