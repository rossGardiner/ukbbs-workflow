"""Numeric, missing-aware environmental inputs shared by neural forecasters.

The upstream climate feature builder controls which calendar years may be used;
this module handles numeric preprocessing and checking that multi-horizon
forecast inputs stay fixed for each location. No environment data is fetched here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_environment_columns(columns: tuple[str, ...]) -> None:
    if (not isinstance(columns, tuple) or
        any(not isinstance(c, str) or not c.strip() for c in columns) or
        len(columns) != len(set(columns))):
        raise ValueError("environment_columns must be a tuple of distinct column names")


class EnvironmentEncoder:
    """Train-only standardisation, plus a separate missingness flag per value."""

    def __init__(self, columns: tuple[str, ...]):
        validate_environment_columns(columns)
        self.columns = columns
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    @property
    def size(self) -> int:
        return 2 * len(self.columns)

    def _values(self, frame: pd.DataFrame) -> np.ndarray:
        absent = sorted(set(self.columns) - set(frame.columns))
        if absent:
            raise ValueError(f"Missing environmental features: {absent}")
        if not self.columns:
            return np.empty((len(frame), 0), dtype=float)
        values = frame[list(self.columns)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError("Environmental features must not contain infinity")
        return values

    def fit(self, train: pd.DataFrame) -> "EnvironmentEncoder":
        values = self._values(train)
        if values.shape[1] == 0:
            self.mean = self.scale = np.empty(0, dtype=float)
            return self
        # Reject entirely unavailable variables: silently training on missing
        # indicators alone would conceal a broken climate/coordinates join.
        availability = np.isfinite(values).sum(axis=0)
        if (availability == 0).any():
            missing = [c for c, n in zip(self.columns, availability) if n == 0]
            raise ValueError(f"No observed training values for environmental features: {missing}")
        self.mean = np.nanmean(values, axis=0)
        self.scale = np.nanstd(values, axis=0)
        self.scale[self.scale < 1e-6] = 1.0
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.mean is None or self.scale is None:
            raise RuntimeError("Fit EnvironmentEncoder on training data first")
        values = self._values(frame)
        missing = np.isnan(values)
        scaled = np.where(missing, 0.0, (values - self.mean) / self.scale)
        return np.concatenate([scaled, missing.astype(float)], axis=1).astype(np.float32)

    def all_missing(self, count: int) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("Fit EnvironmentEncoder first")
        return np.concatenate([
            np.zeros((count, len(self.columns))),
            np.ones((count, len(self.columns))),
        ], axis=1).astype(np.float32)


def fixed_site_environment(
    future: pd.DataFrame, columns: tuple[str, ...], encoder: EnvironmentEncoder,
    *, site_col: str = "OS_GRID_REF",
) -> dict[str, np.ndarray]:
    """Require each site's feature vector to be identical across test horizons.

    This catches accidental joins of future observed climate to later test
    years; the caller still owns the forecast-origin/publication-date policy.
    """
    if not columns:
        return {}
    if site_col not in future:
        raise ValueError(f"Future observations lack {site_col}")
    encoded = encoder.transform(future)
    result: dict[str, np.ndarray] = {}
    for site, vector in zip(future[site_col], encoded):
        key = str(site)
        if key in result and not np.array_equal(result[key], vector):
            raise ValueError(
                f"Environmental features vary across forecast horizons at site {key}; "
                "freeze climate at the forecast origin"
            )
        result[key] = vector.copy()
    return result
