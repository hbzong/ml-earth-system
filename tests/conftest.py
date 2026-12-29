"""Tiny synthetic lat-lon fields mimicking the WeatherBench 2 64×32 grid."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

N_LAT, N_LON = 32, 64


@pytest.fixture
def lat() -> np.ndarray:
    """``(32,)`` equiangular cell-centre latitudes, ascending (-87.1875 .. 87.1875)."""
    return np.linspace(-90 + 180 / N_LAT / 2, 90 - 180 / N_LAT / 2, N_LAT)


@pytest.fixture
def lon() -> np.ndarray:
    """``(64,)`` longitudes 0 .. 354.375."""
    return np.arange(N_LON) * 360 / N_LON


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def fields(rng: np.random.Generator) -> np.ndarray:
    """``(time=6, channel=3, lat, lon)`` random fields."""
    return rng.standard_normal((6, 3, N_LAT, N_LON))


@pytest.fixture
def field_da(lat: np.ndarray, lon: np.ndarray, rng: np.random.Generator) -> xr.DataArray:
    """Two years of 6-hourly ``(time, channel, lat, lon)`` with a seasonal cycle + noise."""
    time = pd.date_range("2001-01-01", "2002-12-31T18", freq="6h")
    doy = time.day_of_year.values
    seasonal = np.sin(2 * np.pi * doy / 365.25)[:, None, None, None]
    data = 10 * seasonal + rng.standard_normal((len(time), 2, N_LAT, N_LON))
    return xr.DataArray(
        data.astype(np.float32),
        dims=("time", "channel", "lat", "lon"),
        coords={"time": time, "channel": ["a", "b"], "lat": lat, "lon": lon},
    )
