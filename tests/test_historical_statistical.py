import unittest
import numpy as np
import pandas as pd
from itertools import combinations
from ukbbs import run_forecast
from ukbbs.statistical import (HistoricalStatisticalConfig,HistoricalStatisticalForecaster,StatisticalConfig,StatisticalForecaster,MODEL_NAMES)
from ukbbs._stats_models.historical import lag_windows
from test_statistical import StatisticalTests as Fixture

class HistoricalTests(unittest.TestCase):
    def setUp(self):
        s=Fixture(); s.setUp()
        for k in ('task','train','test','sites','env','locations'): setattr(self,k,getattr(s,k))
        self.train=self.train.loc[self.train.year.ne(2001)].copy()
        self.train=self.train.loc[~((self.train.OS_GRID_REF=='S00')&self.train.year.isin([2010,2012]))]
        rng=np.random.default_rng(20)
        self.env['rainfall']=rng.normal(900,100,len(self.env)); self.env.loc[self.env.index[3],'tas']=np.nan
        self.cols=tuple(f'lc_{i}' for i in range(11))
        self.land=pd.DataFrame(rng.dirichlet(np.ones(11),len(self.sites)),columns=self.cols).assign(OS_GRID_REF=self.sites)
    def test_lag_indexing(self):
        raw=np.arange(20.).reshape(10,1,2); x=lag_windows(raw,8)
        self.assertTrue(np.isnan(x[:7]).all())
        np.testing.assert_array_equal(x[7,0],np.r_[raw[:8,0,0],raw[:8,0,1]])
        np.testing.assert_array_equal(x[-1,0],np.r_[raw[2:,0,0],raw[2:,0,1]])
    def test_all_designs_and_baselines(self):
        for name in MODEL_NAMES:
            for n in range(3):
                for subset in combinations(('tas','rainfall'),n):
                    for lc in (False,True):
                        with self.subTest(model=name,subset=subset,land=lc):
                            cfg=HistoricalStatisticalConfig(model=name,forecast_origin=2012,environment_columns=subset,landcover_columns=self.cols if lc else (),gam_penalty=.01)
                            m=HistoricalStatisticalForecaster(cfg,locations=self.locations,environment_table=self.env,landcover_table=self.land)
                            report=run_forecast(m,self.train,self.test,self.task)
                            self.assertEqual(report.metrics['n_scored'],len(self.test))
                            self.assertTrue(np.isfinite(report.predictions.prediction).all())
                            if not subset and not lc:
                                ref=StatisticalForecaster(StatisticalConfig(model=name,forecast_origin=2012,gam_penalty=.01),locations=self.locations)
                                p=run_forecast(ref,self.train,self.test,self.task)
                                np.testing.assert_array_equal(report.predictions.prediction,p.predictions.prediction)
                            else:
                                future=self.test.drop(columns=self.task.target)
                                m.environment_table.loc[m.environment_table.year>2012,['tas','rainfall']]=1e9
                                np.testing.assert_array_equal(report.predictions.prediction,m.predict(future).prediction)
    def test_future_weather_does_not_affect_fit(self):
        for name in ('Gompertz','Growth GAM'):
            cfg=HistoricalStatisticalConfig(model=name,forecast_origin=2012,environment_columns=('tas','rainfall'),landcover_columns=self.cols)
            env2=self.env.copy(); env2.loc[env2.year>2012,['tas','rainfall']]=-1e9
            a=HistoricalStatisticalForecaster(cfg,environment_table=self.env,landcover_table=self.land)
            b=HistoricalStatisticalForecaster(cfg,environment_table=env2,landcover_table=self.land)
            p=run_forecast(a,self.train,self.test,self.task); q=run_forecast(b,self.train,self.test,self.task)
            np.testing.assert_array_equal(p.predictions.prediction,q.predictions.prediction)
            self.assertEqual(a.fit_info,b.fit_info)

if __name__=='__main__': unittest.main()
