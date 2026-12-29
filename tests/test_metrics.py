"""Tests for latitude-weighted RMSE and ACC."""

from __future__ import annotations

import numpy as np
import pytest

from earthml.metrics.deterministic import (
    acc,
    acc_per_time,
    latitude_weights,
    rmse,
    rmse_map,
    weighted_spatial_mean,
)


def test_weights_mean_one_and_sum(lat):
    w = latitude_weights(lat)
    assert w.shape == lat.shape
    assert np.isclose(w.mean(), 1.0)
    assert np.isclose(w.sum(), len(lat))
    assert (w > 0).all()


def test_weights_symmetric_and_peak_at_equator(lat):
    w = latitude_weights(lat)
    np.testing.assert_allclose(w, w[::-1])
    assert w.argmax() in (len(lat) // 2 - 1, len(lat) // 2)


def test_weighted_mean_of_constant(lat, lon):
    x = np.full((4, len(lat), len(lon)), 3.5)
    np.testing.assert_allclose(weighted_spatial_mean(x, lat), 3.5)


def test_weighted_mean_rejects_wrong_lat(lat, lon):
    with pytest.raises(ValueError):
        weighted_spatial_mean(np.zeros((len(lat) + 1, len(lon))), lat)


def test_perfect_forecast(fields, lat, rng):
    clim = rng.standard_normal(fields.shape)
    np.testing.assert_allclose(rmse(fields, fields, lat), 0.0, atol=1e-12)
    np.testing.assert_allclose(acc(fields, fields, clim, lat), 1.0)


@pytest.mark.parametrize("offset", [0.5, -2.0, 10.0])
def test_constant_offset_rmse_equals_offset(fields, lat, offset):
    np.testing.assert_allclose(rmse(fields + offset, fields, lat), abs(offset))


def test_rmse_is_sqrt_of_time_mean_mse(lat, lon):
    # Two times with uniform errors 1 and 3: sqrt((1 + 9) / 2), not (1 + 3) / 2.
    truth = np.zeros((2, len(lat), len(lon)))
    fc = np.stack([np.ones_like(truth[0]), 3 * np.ones_like(truth[0])])
    np.testing.assert_allclose(rmse(fc, truth, lat), np.sqrt(5.0))


def test_rmse_weights_equator_more_than_pole(lat, lon):
    truth = np.zeros((1, len(lat), len(lon)))
    pole, equator = truth.copy(), truth.copy()
    pole[:, -1] = 1.0
    equator[:, len(lat) // 2] = 1.0
    assert rmse(equator, truth, lat) > rmse(pole, truth, lat)


def test_acc_sign_and_scale_invariance(fields, lat, rng):
    clim = rng.standard_normal(fields.shape)
    anom = fields - clim
    np.testing.assert_allclose(acc(clim + 2.5 * anom, fields, clim, lat), 1.0)
    np.testing.assert_allclose(acc(clim - anom, fields, clim, lat), -1.0)


def test_acc_zero_anomaly_is_nan_without_warning(fields, lat, rng):
    import warnings

    clim = rng.standard_normal(fields.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = acc_per_time(clim, fields, clim, lat)  # climatology forecast: zero anomaly
    assert np.isnan(a).all()


def test_acc_bounded(fields, lat, rng):
    clim = rng.standard_normal(fields.shape)
    fc = rng.standard_normal(fields.shape)
    a = acc_per_time(fc, fields, clim, lat)
    assert (np.abs(a) <= 1 + 1e-12).all()


def test_shapes(fields, lat, rng):
    t, c, h, w = fields.shape
    clim = rng.standard_normal(fields.shape)
    assert rmse(fields, fields, lat).shape == (c,)
    assert acc(fields, fields, clim, lat).shape == (c,)
    assert acc_per_time(fields, fields, clim, lat).shape == (t, c)
    assert rmse_map(fields, fields).shape == (c, h, w)
    # Extra leading dims (e.g. lead time) are carried through.
    stacked = fields[:, None].repeat(4, axis=1)
    assert rmse(stacked, stacked, lat).shape == (4, c)


def test_shape_mismatch_raises(fields, lat):
    with pytest.raises(ValueError):
        rmse(fields, fields[:, :2], lat)
