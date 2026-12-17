"""Shared single-species, known-square experiment used by notebooks 14–17."""

import numpy as np
import pandas as pd

from .evaluation import EvaluationResult, evaluate_forecasts
from .forecasting import ForecastTask, chronological_split


def select_sites(
    observations: pd.DataFrame,
    *,
    task: ForecastTask,
    origin: int,
    end_year: int,
    max_sites: int | None,
    sites=None,
):
    """Split one species before climate trimming. Preserve site order for graph slots.

    A recorded zero counts towards coverage. Unrecorded years are never filled.
    An explicit site list overrides the cap and must have training history.
    """
    if observations.species.nunique() != 1:
        raise ValueError("Select exactly one species before ranking sites")
    if end_year <= origin:
        raise ValueError("Evaluation must end after the forecast origin")
    train, test = chronological_split(observations, train_through=origin, task=task)
    counts = train.groupby("OS_GRID_REF")[task.target].count()
    # Keep the original notebook sort, including its handling of tied counts.
    ranked = counts[counts > 0].sort_values(ascending=False).index
    if sites is None:
        if max_sites is not None and max_sites < 1:
            raise ValueError("max_sites must be positive or None")
        sites = ranked[:max_sites]
    else:
        sites = pd.Index(sites)
        if sites.has_duplicates or not sites.isin(ranked).all():
            raise ValueError("Duplicate sites or sites without training history")
    train = train.loc[train.OS_GRID_REF.isin(sites)].copy()
    test = test.loc[test.OS_GRID_REF.isin(sites) & test.year.le(end_year)].copy()
    if test.empty or test[task.target].isna().any():
        raise ValueError("Expected a nonempty set of observed test counts")
    return train, test, sites


def graph_predictions(counts, sites, origin, test, task):
    """Look up a dense site × horizon forecast only at requested observations."""
    counts = np.asarray(counts)
    if (
        counts.ndim != 2
        or counts.shape[0] != len(sites)
        or not np.isfinite(counts).all()
    ):
        raise ValueError("Expected finite forecasts for every site and horizon")
    rows = pd.Index(sites).get_indexer(test.OS_GRID_REF)
    cols = test.year.to_numpy() - origin - 1
    if (rows < 0).any() or (cols < 0).any() or (cols >= counts.shape[1]).any():
        raise ValueError("Test square or year outside forecast grid")
    return test[task.keys].assign(prediction=counts[rows, cols])


def graph_report(test, predictions, task) -> EvaluationResult:
    """Score fresh or cached forecasts against current observations by key."""
    report = evaluate_forecasts(test, predictions, task)
    frame = report.predictions
    if task.target in predictions:
        saved = predictions.set_index(task.keys)[task.target]
        actual = frame.set_index(task.keys)[task.target]
        if not np.array_equal(
            saved.reindex(actual.index).to_numpy(), actual.to_numpy()
        ):
            raise ValueError("Cached counts differ from current test observations")
    # Keep the column names used by existing plots and saved runs.
    frame["error"] = frame["residual"]
    frame["squared_error"] = frame["error"] ** 2
    return report
