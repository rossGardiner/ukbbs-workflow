import unittest

from examples.trace_forecast import example
from ukbbs import ForecastTask
from ukbbs.benchmark import graph_predictions, graph_report, select_sites
import pandas as pd


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.task = ForecastTask(target="count")
        self.sites, self.train, self.baseline = example()
        self.test = self.baseline.predictions[self.task.keys + ["count"]]

    def test_walkthrough(self):
        self.assertEqual(list(self.sites), ["A", "B"])
        self.assertEqual(self.baseline.metrics["n_scored"], 3)
        self.assertAlmostEqual(self.baseline.metrics["mae"], 8 / 3)
        self.assertEqual(self.baseline.metrics["bias"], 2)

    def test_future_coverage_does_not_change_selection(self):
        extra = pd.DataFrame(
            dict(OS_GRID_REF="B", species="BT", year=[2014, 2015, 2016], count=12)
        )
        data = pd.concat([self.train, self.test, extra], ignore_index=True)
        kwargs = dict(task=self.task, origin=2012, end_year=2015, max_sites=1)
        _, test, sites = select_sites(data, **kwargs)
        self.assertEqual(list(sites), ["A"])
        self.assertEqual(test.year.tolist(), [2013, 2015])
        _, test, sites = select_sites(data, sites=["B", "A"], **kwargs)
        self.assertEqual(list(sites), ["B", "A"])
        self.assertEqual(test.year.max(), 2015)
        for invalid in [["C"], ["A", "A"]]:
            with self.assertRaises(ValueError):
                select_sites(data, sites=invalid, **kwargs)

    def test_reversed_site_order_and_missing_year(self):
        grid = [[7, 99, 99], [0, 99, 0]]
        pred = graph_predictions(grid, ["B", "A"], 2012, self.test, self.task)
        report = graph_report(self.test, pred.iloc[::-1], self.task)
        self.assertEqual(report.metrics, self.baseline.metrics)
        self.assertEqual(report.predictions.squared_error.tolist(), [4, 1, 25])

    def test_reject_stale_predictions(self):
        for column, value in [
            ("year", 2016),
            ("count", 999),
            ("prediction", float("nan")),
        ]:
            cached = self.baseline.predictions.copy()
            cached.loc[0, column] = value
            with self.assertRaises(ValueError):
                graph_report(self.test, cached, self.task)

    def test_outside_grid(self):
        for origin in [2011, 2013]:
            with self.assertRaises(ValueError):
                graph_predictions(
                    [[1] * 3] * 2, self.sites, origin, self.test, self.task
                )
