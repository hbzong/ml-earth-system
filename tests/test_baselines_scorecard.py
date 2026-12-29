"""Tests for baseline forecasters, scoring and scorecard rendering."""

from __future__ import annotations

import numpy as np

from earthml.data.era5 import TIME_STEP, compute_climatology
from earthml.metrics.deterministic import rmse
from earthml.metrics.scorecard import (
    ScoreResult,
    format_rmse,
    render_scorecard,
    score_forecaster,
    select_init_times,
)
from earthml.models.baselines import Climatology, Persistence


class Perfect:
    name = "perfect"

    def __init__(self, truth):
        self.truth = truth

    def forecast(self, init_times, n_steps):
        leads = np.arange(1, n_steps + 1) * TIME_STEP
        valid = (init_times[:, None] + leads).ravel()
        out = self.truth.sel(time=valid).values
        return out.reshape(len(init_times), n_steps, *out.shape[1:])


def test_persistence_repeats_initial_state(field_da):
    inits = field_da["time"].values[[0, 5]]
    fc = Persistence(field_da).forecast(inits, 3)
    assert fc.shape == (2, 3, 2, 32, 64)
    for s in range(3):
        np.testing.assert_array_equal(fc[:, s], field_da.values[[0, 5]])


def test_climatology_forecast_uses_valid_time(field_da):
    clim = compute_climatology(field_da)
    inits = field_da["time"].values[:1]  # 2001-01-01T00
    fc = Climatology(clim).forecast(inits, 2)
    # Lead 2 = 12 UTC on day-of-year 1.
    np.testing.assert_allclose(fc[0, 1], clim.sel(dayofyear=1, hour=12).values)


def test_score_perfect_and_persistence(field_da):
    clim = compute_climatology(field_da)
    n_steps = 4
    inits = select_init_times(field_da, "2001-02-01", "2001-03-01", 2, n_steps)
    perfect = score_forecaster(Perfect(field_da), field_da, clim, inits, n_steps, batch_size=7)
    assert perfect.rmse.shape == (n_steps, 2)
    np.testing.assert_allclose(perfect.rmse, 0.0, atol=1e-6)
    np.testing.assert_allclose(perfect.acc, 1.0, atol=1e-6)

    pers = score_forecaster(
        Persistence(field_da), field_da, clim, inits, n_steps, batch_size=5, map_lead_steps=[2]
    )
    # Batched accumulation matches a direct computation at lead step 2.
    lat = field_da["lat"].values
    fc = field_da.sel(time=inits).values
    obs = field_da.sel(time=inits + 2 * TIME_STEP).values
    np.testing.assert_allclose(pers.rmse[1], rmse(fc, obs, lat), rtol=1e-5)
    assert pers.maps[2].shape == (2, 32, 64)


def test_select_init_times_drops_unverifiable(field_da):
    inits = select_init_times(field_da, "2002-12-30", "2002-12-31T18", 1, 4)
    assert inits[-1] + 4 * TIME_STEP <= field_da["time"].values[-1]


def test_scorecard_json_and_render(tmp_path):
    leads = np.arange(1, 41) * 6
    r = ScoreResult(
        "persistence", ["z500", "t850"], leads, np.ones((40, 2)), np.full((40, 2), 0.9), 10
    )
    r.to_json(tmp_path / "p.json")
    loaded = ScoreResult.from_json(tmp_path / "p.json")
    text = render_scorecard([loaded], commit="abc123", date="2026-01-01")
    assert "abc123" in text and "2026-01-01" in text
    assert "## z500" in text and "## t850" in text
    assert "| model | day 1 | day 3 | day 5 | day 7 | day 10 |" in text
    assert "| persistence | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |" in text
    assert "| persistence | 0.900 |" in text


def test_format_rmse():
    assert [format_rmse(v) for v in (1035.4, 801.2, 12.34, 2.7, 0.931)] == [
        "1035",
        "801",
        "12.3",
        "2.70",
        "0.93",
    ]


def test_scorecard_undefined_acc_shows_na():
    leads = np.arange(1, 41) * 6
    r = ScoreResult(
        "climatology", ["z500"], leads, np.full((40, 1), 801.2), np.full((40, 1), np.nan), 10
    )
    text = render_scorecard([r], commit="abc123", date="2026-01-01")
    assert "| climatology | 801 | 801 | 801 | 801 | 801 |" in text
    assert "| climatology | n/a | n/a | n/a | n/a | n/a |" in text
    assert "ACC is undefined" in text
