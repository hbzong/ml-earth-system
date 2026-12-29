"""Tests for ERA5 helpers using synthetic data (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from earthml.data.era5 import (
    ERA5Dataset,
    NormStats,
    VariableSpec,
    check_time_axis,
    climatology_at,
    compute_climatology,
    compute_norm_stats,
    stack_variables,
)


def _wb2_like(lat, lon):
    time = pd.date_range("2018-01-01", periods=4, freq="6h")
    lat_desc = lat[::-1]  # store order should not matter
    shape3 = (len(time), len(lat), len(lon))
    return xr.Dataset(
        {
            "geopotential": (
                ("time", "level", "latitude", "longitude"),
                np.stack([np.full(shape3, 1.0), np.full(shape3, 2.0)], axis=1),
            ),
            "2m_temperature": (("time", "latitude", "longitude"), np.full(shape3, 3.0)),
        },
        coords={"time": time, "level": [500, 850], "latitude": lat_desc, "longitude": lon},
    )


def test_stack_variables(lat, lon):
    ds = _wb2_like(lat, lon)
    specs = [VariableSpec("geopotential", 850, "z850"), VariableSpec("2m_temperature")]
    da = stack_variables(ds, specs)
    assert da.dims == ("time", "channel", "lat", "lon")
    assert list(da["channel"].values) == ["z850", "2m_temperature"]
    assert (np.diff(da["lat"].values) > 0).all()
    np.testing.assert_allclose(da.isel(channel=0), 2.0)
    np.testing.assert_allclose(da.isel(channel=1), 3.0)


def test_check_time_axis_detects_gap(field_da):
    check_time_axis(field_da)
    with pytest.raises(ValueError):
        check_time_axis(field_da.isel(time=[0, 1, 3]))


def test_norm_stats_roundtrip(field_da, tmp_path):
    stats = compute_norm_stats(field_da)
    normed = stats.normalize(field_da.values)
    np.testing.assert_allclose(normed.mean(axis=(0, 2, 3)), 0.0, atol=1e-4)
    np.testing.assert_allclose(normed.std(axis=(0, 2, 3)), 1.0, atol=1e-4)
    np.testing.assert_allclose(stats.denormalize(normed), field_da.values, atol=1e-4)
    stats.to_json(tmp_path / "stats.json")
    loaded = NormStats.from_json(tmp_path / "stats.json")
    assert loaded.channels == stats.channels
    np.testing.assert_allclose(loaded.mean, stats.mean)


def test_climatology_matches_manual_mean(field_da):
    clim = compute_climatology(field_da)
    assert clim.dims == ("dayofyear", "hour", "channel", "lat", "lon")
    assert set(clim["hour"].values) == {0, 6, 12, 18}
    t = np.datetime64("2001-03-15T12")
    expected = field_da.sel(time=["2001-03-15T12", "2002-03-15T12"]).mean("time").values
    np.testing.assert_allclose(climatology_at(clim, np.array([t]))[0], expected, rtol=1e-5)


def test_dataset_windows():
    data = np.arange(10, dtype=np.float32)[:, None, None, None] * np.ones((10, 2, 4, 8))
    ds = ERA5Dataset(data, history=2, rollout_steps=3, stride=1)
    assert len(ds) == 10 - 5 + 1
    x, y = ds[0]
    assert x.shape == (2, 2, 4, 8) and y.shape == (3, 2, 4, 8)
    assert x[:, 0, 0, 0].tolist() == [0, 1]
    assert y[:, 0, 0, 0].tolist() == [2, 3, 4]
    x, y = ds[len(ds) - 1]
    assert y[-1, 0, 0, 0] == 9
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_dataset_stride():
    data = np.zeros((20, 1, 2, 2), dtype=np.float32)
    assert len(ERA5Dataset(data, history=1, rollout_steps=1, stride=4)) == 5
