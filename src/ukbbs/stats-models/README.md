# Coauthor statistical forecast models in UKBBS

## Layout and provenance

`upstream/models.py`, `upstream/run.py`, `upstream/README.md` and
`upstream/requirements.txt` are byte-for-byte copies from
`butterfly-forecast-sp01.zip`. The original butterfly benchmark expects its own
reference data, which are not duplicated here. Do not edit the upstream files.
`missing.py` implements UKBBS missing-observation extensions; `adapter.py`
handles the UKBBS protocol. The public import is `ukbbs.statistical` because
`stats-models` contains a hyphen. The existing UKBBS modules are unchanged.

Use the repository source tree (`PYTHONPATH=src` or insert the repository's
`src` directory in `sys.path`, as in the notebook). If building a wheel rather
than running from source, include the `stats-models` directory and its nested
Python files as package data in your build configuration. The original source
archive did not include a root `pyproject.toml`, so this integration does not
modify the build configuration. The additional dependencies are SciPy,
scikit-learn and threadpoolctl; consult upstream/requirements.txt for the
coauthor's exact reference versions. The integration tests were run on the
versions present in the development environment, not the original pinned set.

## Usage

```python
from ukbbs import ForecastTask, chronological_split, run_forecast, save_forecast_results
from ukbbs.statistical import StatisticalConfig, StatisticalForecaster, MODEL_NAMES

task = ForecastTask()
# Select one species and the intended training sites before fitting.
# train, test = chronological_split(observations, train_through=2012, task=task)
# restrict test to 2013–2018 and sites present in training
model = StatisticalForecaster(
    StatisticalConfig(model='Spatial mesh', forecast_origin=2012, horizons=6),
    locations=locations,  # OS_GRID_REF, easting, northing; EPSG:3035 metres
)
report = run_forecast(model, train, test, task)
print(report.metrics, model.fit_info)
folder = save_forecast_results(report, output_root='data/predictions',
    model_name='Statistical spatial mesh — bird only', task=task,
    model_params={'horizons': 6, 'mesh_spacing_km': 135., 'mesh_range_km': 300.},
    run_config={'forecast_origin': 2012, 'test_end_year': 2018})
```

Model names: `Local level`, `Dynamic factors`, `Gompertz`, `Spatial mesh`,
`Growth GAM`. Fit one species at a time. Sites are sorted and explicitly aligned
with coordinates and covariates. Annual panels contain every calendar year,
including excluded survey years (missing observations, NOT zeros).
Unknown sites, missing coordinates, duplicate keys, invalid counts and
nonfinite predictions fail explicitly. Output is exactly the requested keys,
with a `prediction` in count units, transformed by `expm1(max(log_prediction,0))`
as in the coauthor's benchmark. UKBBS scores observed counts only, using its
existing evaluator. No latent population ground truth exists in UKBBS.

## What is preserved and what is adapted

- Complete panels dispatch directly to the unmodified upstream classes;
  `missing='error'` enforces this mode. Model equations, starting parameters,
  likelihood optimisation, spline basis, ridge penalty scaling, fixed national/
  regional factors and mesh defaults are preserved.
- Local level and Gompertz with missing observations use the same Gaussian
  state transition and observation equations. The likelihood includes observed
  values only; the state advances through missing years. Centering uses the mean
  of observed log counts, and the likelihood is divided by observed count.
- For dynamic factors and mesh, partially observed site panels cannot be
  independently filtered in rotated spatial modes. The missing-aware version
  uses the original covariance components in site coordinates and an exact
  Gaussian Kalman update on observed sites. This is mathematically the same
  model, not mean imputation or an independent approximation. It is much more
  computationally expensive (dense covariance, roughly cubic in sites per
  likelihood evaluation), so start with 300 sites or fewer. Convergence errors
  are reported rather than silently changing the optimizer.
- Growth GAM retains the four historical covariates, spline and horizon-specific
  regressions. Training growth responses require observed counts at both origin
  and target. Missing historical lag predictors use the last observation at or
  before the lag cutoff; if none, use current abundance (neutral growth). The
  historical mean uses observed years. When a site's forecast-origin count is
  missing, predict from the last observed level as the origin-level proxy;
  forecast horizons still count calendar years from the fixed origin. These
  are explicit adaptations of the GAM predictor design, not exact reproduction
  of the complete-panel method on irregular data. No target or observation panel
  is filled; report the number of missing-origin sites and training rows by
  horizon. This policy should be revisited in sensitivity analysis if needed.
- The upstream GAM tunes its ridge penalty using a pre-test temporal holdout
  and log1p RMSE. All six original candidate penalties are retained. When the
  requested six-year holdout cannot fit with at least eight history years and
  sufficient training responses, the adapter selects the longest feasible
  validation horizon and refits all requested forecast horizons on the full
  training data. E.g. 1994–2012 (19 calendar years) uses five validation years
  2008–2012 with origin 2007, then refits six forecast horizons. Actual available
  observations must still support each training regression. `gam_penalty` can
  explicitly fix the penalty, skipping selection. `fit_info` records the split.
- These are native full-history statistical methods. They do not automatically
  share GraFITi's eight-year input window or rolling-origin training examples.
  Use identical site selection, train cutoff and scoring rows; the notebook
  optionally aligns the first training year with NB14. Do not claim identical
  information windows for models with different historical designs.

## Optional environmental inputs

Use `environment_columns=('tas','rainfall')` or your actual annual column
names and pass an `environment_table` with `OS_GRID_REF`, `year`, and these
columns. The table must cover every retained site/year, including missing bird
survey years. Covariates are not silently filled. The default is bird only and
requires neither HadUK files nor land cover. `weather='climatology'` averages
training features separately for each site and uses these values in every future
year, matching the coauthor's forecasting scenario. `weather='realised'`
explicitly opts in to supplied future climate; do not compare it as an
operational forecast with historical-only GraFITi. GAM penalty validation uses
realised exposures *inside the training period*, like the coauthor's code.
Future request-frame columns are ignored. The upstream `seasonal_features`
function is also exposed for monthly anomaly data, if reproducing that exact
feature transformation. Raw UKBBS annual climate is a different environmental
feature design. No novel land-cover model is implemented: static land cover in
transition forcing would not be equivalent to NB14's embedding conditioning.
A habitat-equilibrium extension should be designed and evaluated separately.

## Tests

From the repository root:

```
PYTHONPATH=src python -m unittest discover -s tests -p test_statistical.py -v
```

Tests compare all five complete-panel predictions directly with upstream,
verify masked Kalman filters against the original at fixed parameters on complete
panels, check GAM design equivalence without missing observations, and exercise
missing years, observed zeros, partial site histories, sparse future requests,
null test targets, climatology leakage protection and prediction exports. They
use synthetic data only; real UKBBS fitting and runtime at 300 sites are not yet
verified.
