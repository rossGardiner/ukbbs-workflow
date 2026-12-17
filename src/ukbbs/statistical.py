"""Public import path for the coauthor statistical forecasting adapters.

The user-requested source folder has a hyphen, so load it as a private package
without changing sys.path or shadowing another project's `models` module.
"""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import sys

_name = __package__ + '._stats_models'
_root = Path(__file__).resolve().parent / 'stats-models'
if _name not in sys.modules:
    _spec = spec_from_file_location(_name, _root / '__init__.py',
                                    submodule_search_locations=[str(_root)])
    _module = module_from_spec(_spec)
    sys.modules[_name] = _module
    try:
        _spec.loader.exec_module(_module)
    except Exception:
        sys.modules.pop(_name, None)
        raise
else:
    _module = sys.modules[_name]

StatisticalForecaster = _module.StatisticalForecaster
StatisticalConfig = _module.StatisticalConfig
MODEL_NAMES = _module.MODEL_NAMES
seasonal_features = _module.seasonal_features
__all__ = ['StatisticalForecaster', 'StatisticalConfig', 'MODEL_NAMES', 'seasonal_features']

# Optional historical-climate/habitat extension. Existing NB16 API is unchanged.
from importlib import import_module
_historical = import_module(_name + '.historical')
HistoricalStatisticalConfig = _historical.HistoricalStatisticalConfig
HistoricalStatisticalForecaster = _historical.HistoricalStatisticalForecaster
__all__ += ['HistoricalStatisticalConfig', 'HistoricalStatisticalForecaster']
