"""CPU smoke tests. Install .[research,statistics] first. No downloads or survey files."""

import unittest

import numpy as np
import pandas as pd
import torch

from ukbbs import ForecastTask, LastValueForecaster, run_forecast
from ukbbs.benchmark import graph_predictions, graph_report, select_sites
from ukbbs.grafiti import GraFITiConfig, GraFITiForecaster
from ukbbs.mlp import MLPConfig, OneYearMLPForecaster
from ukbbs.site_graph import SiteGraph
from ukbbs.statistical import (
    MODEL_NAMES,
    HistoricalStatisticalConfig,
    HistoricalStatisticalForecaster,
    StatisticalConfig,
    StatisticalForecaster,
)

ORIGIN = 2012
HORIZON = 2


class ModelSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        cls.task = ForecastTask(target="count")
        # Two locations per quadrant for the dynamic factors model.
        i = np.arange(8)
        cls.locations = pd.DataFrame(
            {
                "OS_GRID_REF": [f"S{x}" for x in i],
                "easting": 3500000 + 90000 * (i % 4),
                "northing": 3200000 + 130000 * (i // 4) + 3000 * i,
                "woodland": (i + 1) / 10,
            }
        )
        panel = cls.locations.merge(
            pd.DataFrame({"year": range(1994, ORIGIN + HORIZON + 1)}), how="cross"
        )
        panel["species"] = "BT"
        panel["count"] = rng.poisson(3 + panel.woodland * 8)
        panel.loc[0, "count"] = 0
        cls.weather = panel.loc[panel.year <= ORIGIN, ["OS_GRID_REF", "year"]].copy()
        cls.weather["temp"] = rng.normal(size=len(cls.weather))
        cls.weather["rain"] = rng.uniform(size=len(cls.weather))
        # Missing training years, including one at the origin, and one absent test row.
        panel = panel.drop(index=[5, 18, 20, 35, 52])
        cls.train, cls.test_rows, cls.sites = select_sites(
            panel,
            task=cls.task,
            origin=ORIGIN,
            end_year=ORIGIN + HORIZON,
            max_sites=None,
        )

    def check_report(self, report):
        self.assertEqual(report.metrics["n_scored"], 15)
        self.assertEqual(report.metrics["n_unscored"], 0)
        self.assertTrue(np.isfinite(list(report.metrics.values())).all())
        frame = report.predictions
        self.assertTrue((frame.prediction >= 0).all())
        self.assertAlmostEqual(
            report.metrics["mae"], (frame["count"] - frame.prediction).abs().mean()
        )

    def check_model(self, model):
        report = run_forecast(model, self.train, self.test_rows, self.task)
        self.check_report(report)
        # Predictions must also work with shuffled rows and no test labels.
        future = self.test_rows.drop(columns="count").iloc[::-1]
        again = model.predict(future)

        def ordered(frame):
            return frame.set_index(self.task.keys).prediction.sort_index()

        pd.testing.assert_series_equal(
            ordered(report.predictions), ordered(again), check_dtype=False
        )

    def test_last_value(self):
        self.check_model(LastValueForecaster())

    def test_mlp(self):
        for cols in [(), ("woodland",)]:
            with self.subTest(features=cols):
                self.check_model(
                    OneYearMLPForecaster(
                        MLPConfig(epochs=1, hidden_sizes=(8,), environment_columns=cols)
                    )
                )

    def test_reference_grafiti(self):
        for cols in [(), ("woodland",)]:
            with self.subTest(features=cols):
                cfg = GraFITiConfig(
                    context_years=4,
                    max_horizon=HORIZON,
                    sites_per_graph=3,
                    epochs=1,
                    latent_dim=8,
                    attention_heads=2,
                    layers=1,
                    device="cpu",
                    environment_columns=cols,
                )
                env = self.weather[["OS_GRID_REF", "year"]].merge(self.locations)
                env = pd.concat([env, self.locations.assign(year=ORIGIN + 1)])
                self.check_model(
                    GraFITiForecaster(cfg, environment_table=env if cols else None)
                )

    def test_statistics(self):
        self.assertEqual(len(MODEL_NAMES), 5)
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                cfg = StatisticalConfig(
                    model=name, horizons=HORIZON, forecast_origin=ORIGIN
                )
                self.check_model(StatisticalForecaster(cfg, locations=self.locations))

    def test_historical_statistics(self):
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                cfg = HistoricalStatisticalConfig(
                    model=name,
                    horizons=HORIZON,
                    forecast_origin=ORIGIN,
                    history_years=3,
                    environment_columns=("temp", "rain"),
                    landcover_columns=("woodland",),
                )
                self.check_model(
                    HistoricalStatisticalForecaster(
                        cfg,
                        locations=self.locations,
                        environment_table=self.weather,
                        landcover_table=self.locations,
                    )
                )

    def test_site_graph(self):
        # Exercise notebook 14/15's model directly, without executing notebook cells.
        for mode in ("birds", "lags", "channels"):
            with self.subTest(mode=mode):
                self.check_site_graph(mode)

    def check_site_graph(self, mode):
        context = 4
        slots = 3
        groups = 3  # 8 sites and a padding slot
        channels = [0, 1, 2] if mode == "channels" else [0]
        static_dim = {"birds": 0, "channels": 1, "lags": 1 + 2 * context}[mode]
        model = SiteGraph(
            context, HORIZON, channels * slots, static_dim, 8, 2, 1, slots, 3
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        cover = (
            self.locations.set_index("OS_GRID_REF")
            .loc[self.sites, "woodland"]
            .to_numpy()
        )

        def grid(frame, column, years):
            table = frame.pivot(index="OS_GRID_REF", columns="year", values=column)
            return table.reindex(index=self.sites, columns=years).to_numpy()

        def forward(origin):
            years = range(origin - context + 1, origin + 1)
            history = [np.log1p(grid(self.train, "count", years))]
            weather = [grid(self.weather, col, years) for col in ("temp", "rain")]
            if mode == "channels":
                history.extend(weather)
            x = np.full((groups * slots, context + HORIZON, len(channels)), np.nan)
            x[:8, :context] = np.stack(history, axis=-1)
            # Query only bird counts. No future measurements or padded sites.
            x[:8, context:, 0] = 0
            x = x.reshape(groups, slots, context + HORIZON, -1).transpose(0, 2, 1, 3)
            x = x.reshape(groups, context + HORIZON, -1)
            static = np.zeros((groups * slots, static_dim))
            if static_dim:
                static[:8, 0] = cover
            if mode == "lags":
                static[:8, 1:] = np.concatenate(weather, axis=1)
            out = model(
                torch.tensor(np.nan_to_num(x), dtype=torch.float32),
                torch.tensor(np.isfinite(x)),
                torch.tensor(
                    static.reshape(groups, slots, static_dim), dtype=torch.float32
                ),
            )
            self.assertEqual(tuple(out.shape), (groups, slots, HORIZON))
            return out.reshape(-1, HORIZON)[:8]

        target = grid(self.train, "count", range(ORIGIN - HORIZON + 1, ORIGIN + 1))
        mask = torch.tensor(np.isfinite(target))
        y = torch.tensor(np.log1p(target), dtype=torch.float32)
        fitted = forward(ORIGIN - HORIZON)
        loss = (fitted[mask] - y[mask]).square().mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        before = model.readout[-1].weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.readout[-1].weight))
        model.eval()
        with torch.no_grad():
            counts = forward(ORIGIN).expm1().clamp_min(0).numpy()
        pred = graph_predictions(counts, self.sites, ORIGIN, self.test_rows, self.task)
        self.check_report(graph_report(self.test_rows, pred, self.task))
