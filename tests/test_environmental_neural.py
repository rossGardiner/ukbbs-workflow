"""Integration checks for optional environmental inputs and fixed-origin safety."""

import numpy as np
import pandas as pd
import pytest

from ukbbs.climate_features import attach_fixed_origin_climate, climate_lag_features
from ukbbs.environment_inputs import EnvironmentEncoder
from ukbbs.evaluation import run_forecast
from ukbbs.forecasting import ForecastTask, chronological_split
from ukbbs.grafiti import GraFITiConfig, GraFITiForecaster
from ukbbs.mlp import MLPConfig, OneYearMLPForecaster
from ukbbs.preprocessing import COUNT_COLUMN


@pytest.fixture
def frames():
    sites = ["AB01", "AB02", "AB03", "AB04"]
    observations = pd.DataFrame(
        [
            {"OS_GRID_REF": site, "species": "CU", "year": year,
             COUNT_COLUMN: float((index + 1) * 2 + (year % 5))}
            for index, site in enumerate(sites)
            for year in range(2000, 2011)
            if not (site == "AB03" and year in (2002, 2005))
        ]
    )
    climate = pd.DataFrame(
        [
            {"OS_GRID_REF": site, "year": year,
             "temperature": 9.0 + index + 0.1 * (year - 1990),
             "rainfall": float(700 + year % 13 + index * 3)}
            for index, site in enumerate(sites)
            for year in range(1994, 2010)
        ]
    )
    climate.loc[(climate.OS_GRID_REF == "AB03") & (climate.year == 2005), "rainfall"] = np.nan
    task = ForecastTask()
    train, test = chronological_split(observations, train_through=2008, task=task)
    train, test = attach_fixed_origin_climate(
        train, test, climate, forecast_origin=2008, history_years=3
    )
    env = tuple(c for c in train if c.startswith("climate_"))
    environment_table = climate_lag_features(
        climate.loc[climate.year.le(2008)], history_years=3, target_years=[2009]
    )
    return task, train, test, env, environment_table


def test_environment_encoder_missing_values_and_fitted_scaling():
    encoder = EnvironmentEncoder(("climate_a_lag1", "climate_b_lag1"))
    x = pd.DataFrame({"climate_a_lag1": [1.0, np.nan, 3.0],
                      "climate_b_lag1": [100.0, 100.0, 100.0]})
    result = encoder.fit(x).transform(x)
    assert result.shape == (3, 4)
    assert np.isfinite(result).all()
    assert result[1, 0] == 0.0
    assert result[1, 2] == 1.0  # missing indicator
    assert result[0, 2] == 0.0
    assert result[0, 3] == 0.0
    with pytest.raises(ValueError, match="No observed training values"):
        EnvironmentEncoder(("x",)).fit(pd.DataFrame({"x": [np.nan, np.nan]}))


def test_climate_fixed_origin_never_uses_future_years(frames):
    _, train, test, cols, table = frames
    assert not train.empty and not test.empty
    # The annual 2009 values are available in the climate table but MUST NOT
    # appear in a 2010 forecast from a 2008 origin.
    assert len(cols) == 6
    for site, rows in test.groupby("OS_GRID_REF"):
        assert rows[list(cols)].nunique(dropna=False).max() == 1
        expected = table.loc[table.OS_GRID_REF.eq(site) & table.year.eq(2009), list(cols)].iloc[0]
        np.testing.assert_allclose(rows[list(cols)].iloc[0], expected, equal_nan=True)


def test_climate_mlp_forecasting_and_frozen_test_covariates(frames):
    task, train, test, cols, _ = frames
    config = MLPConfig(environment_columns=cols, hidden_sizes=(8, 4), epochs=2,
                       batch_size=32)
    model = OneYearMLPForecaster(config)
    report = run_forecast(model, train, test, task)
    assert report.metrics["n_scored"] == len(test)
    assert np.isfinite(report.predictions.prediction).all()
    assert (report.predictions.prediction >= 0).all()
    future = test.drop(columns=task.target)
    changed = future.copy()
    changed.loc[changed.year.eq(2010), cols[0]] += 100.0
    with pytest.raises(ValueError, match="vary across forecast horizons"):
        model.predict(changed)
    # Labels cannot be made available to predict().
    with pytest.raises(ValueError, match="target"):
        model.predict(test)
    # Old no-environment workflow still works.
    baseline = run_forecast(
        OneYearMLPForecaster(MLPConfig(hidden_sizes=(8,), epochs=1)),
        train, test, task
    )
    assert baseline.metrics["n_scored"] == len(test)


def test_grafiti_requires_origin_table_not_test_rows(frames):
    task, train, test, cols, table = frames
    cfg = GraFITiConfig(environment_columns=cols, context_years=3,
                        max_horizon=2, sites_per_graph=2, latent_dim=8,
                        attention_heads=2, layers=1, epochs=1, batch_size=4)
    with pytest.raises(ValueError, match="requires environment_table"):
        GraFITiForecaster(cfg).fit(train, task)
    with pytest.raises(ValueError, match="missing forecast-origin features"):
        GraFITiForecaster(cfg, environment_table=table.loc[~((table.OS_GRID_REF == "AB04") & (table.year == 2009))]).fit(train, task)
    model = GraFITiForecaster(cfg, environment_table=table)
    report = run_forecast(model, train, test, task)
    assert report.metrics["n_scored"] == len(test)
    assert np.isfinite(report.predictions.prediction).all()
    future = test.drop(columns=task.target)
    full = model.predict(future).set_index(task.keys).prediction
    limited = model.predict(future.iloc[[0, 3, 7]]).set_index(task.keys).prediction
    np.testing.assert_allclose(full.loc[limited.index], limited)
    bad = future.copy()
    bad.loc[bad.OS_GRID_REF.eq("AB01"), cols[0]] += 10
    with pytest.raises(ValueError, match="differs from frozen"):
        model.predict(bad)
    # No climate model still follows the original fit/predict contract.
    plain = run_forecast(
        GraFITiForecaster(GraFITiConfig(context_years=3, max_horizon=2,
                        sites_per_graph=2, latent_dim=8, attention_heads=2,
                        layers=1, epochs=1)), train, test, task
    )
    assert plain.metrics["n_scored"] == len(test)
