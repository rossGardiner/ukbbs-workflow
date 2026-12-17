"""Run with PYTHONPATH=src python -m unittest discover -s tests -v."""
import unittest
import tempfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ukbbs import ForecastTask, run_forecast, save_forecast_results
from ukbbs.statistical import StatisticalConfig, StatisticalForecaster, MODEL_NAMES
from ukbbs._stats_models.upstream.models import LocalLevel, StationaryStateSpace, GrowthGAM, factor_modes, mesh_modes
from ukbbs._stats_models.missing import MaskedLocalLevel, MaskedStationary, MaskedGrowthGAM, masked_growth_design
from ukbbs.prediction_comparison import discover_runs

class StatisticalTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(322); self.task=ForecastTask(); self.years=np.arange(1994,2019); self.sites=[f'S{i:02}' for i in range(12)]
        xy=np.column_stack((np.tile([0,100,200,300],3),np.repeat([0,150,300],4)))+np.array([3000,3500])
        self.xy=xy; self.locations=pd.DataFrame({'OS_GRID_REF':self.sites,'easting':xy[:,0]*1000,'northing':xy[:,1]*1000,'coordinate_crs':'EPSG:3035'})
        states=np.zeros((25,12)); states[0]=rng.normal(0,.4,12)
        for t in range(1,25): states[t]=.65*states[t-1]+rng.normal(0,.25,12)+rng.normal(0,.08)
        counts=np.round(np.expm1(2.6+states+rng.normal(0,.1,states.shape))).clip(0)
        self.frame=pd.DataFrame({'year':np.repeat(self.years,12),'OS_GRID_REF':self.sites*25,'species':'BT',self.task.target:counts.ravel()})
        self.train=self.frame[self.frame.year<=2012].copy(); self.test=self.frame[self.frame.year>2012].copy()
        self.env=self.frame[['year','OS_GRID_REF']].assign(tas=rng.normal(10,1,len(self.frame)))
    def test_complete_equivalence(self):
        y=np.log1p(self.train[self.task.target].to_numpy().reshape(19,12)); x=self.env.loc[self.env.year<=2012,'tas'].to_numpy().reshape(19,12,1); f=np.broadcast_to(x.mean(axis=0),(6,12,1))
        constructors=[LocalLevel,lambda:StationaryStateSpace(factor_modes(self.xy)),StationaryStateSpace,lambda:StationaryStateSpace(mesh_modes(self.xy)),lambda:GrowthGAM(.01,6)]
        with threadpool_limits(1):
            for name,ctor in zip(MODEL_NAMES,constructors):
                with self.subTest(name=name):
                    direct=ctor().fit(y,x)
                    pred=direct.predict(y,f) if name=='Growth GAM' else direct.predict(f)
                    model=StatisticalForecaster(StatisticalConfig(model=name,gam_penalty=.01,environment_columns=('tas',)),locations=self.locations,environment_table=self.env)
                    result=run_forecast(model,self.train,self.test,self.task)
                    self.assertEqual(model.fit_info['implementation'],'upstream')
                    np.testing.assert_allclose(result.predictions.prediction,np.expm1(np.maximum(pred,0)).ravel(),rtol=1e-9,atol=1e-9)
    def test_masked_filter_matches_complete_at_fixed_parameters(self):
        y=np.log1p(self.train[self.task.target].to_numpy().reshape(19,12)); y-=y.mean(); x=np.empty((*y.shape,0))
        with threadpool_limits(1):
            for modes in (None,factor_modes(self.xy),mesh_modes(self.xy)):
                k=0 if modes is None else len(modes.labels); p=np.r_[np.log([.7,.12,.03]),.55,np.full(k,np.log(.04))]
                a=StationaryStateSpace(modes); a.n_spatial=k
                b=MaskedStationary(modes); b.n_spatial=k
                if modes is not None: b.components=np.array([(modes.basis*v)@modes.basis.T for v in modes.variances])
                orig=a.filter(p,y if modes is None else y@modes.basis,x); mask=b.filter(p,y,x)
                np.testing.assert_allclose(orig[0],mask[0],atol=1e-12)
                for o,m in zip(orig[1:],mask[1:]): np.testing.assert_allclose(o if modes is None else o@modes.basis.T,m,atol=1e-12)
            p=np.r_[np.log([.12,.03,.8]),.04]; ones=np.ones((*y.shape,1))
            a=LocalLevel().filter(p,y,ones); b=MaskedLocalLevel().filter(p,y,ones)
            np.testing.assert_allclose(a[0],b[0],atol=1e-12); np.testing.assert_allclose(a[1],b[1],atol=1e-12)
            a=GrowthGAM(.01,6).fit(y,x); b=MaskedGrowthGAM(.01,6).fit(y,x); f=np.empty((6,12,0))
            np.testing.assert_allclose(a.predict(y,f),b.predict(y,f),atol=1e-10)
    def test_missing_and_exports(self):
        tr=self.train.loc[self.train.year.ne(2001)].copy(); tr=tr.loc[~((tr.OS_GRID_REF=='S00') & tr.year.isin([2009,2011,2012]))]; tr.loc[tr.index[5],self.task.target]=np.nan; tr.loc[tr.index[6],self.task.target]=0
        test=self.test.sample(frac=.65,random_state=8).copy(); test.loc[test.index[0],self.task.target]=np.nan
        with tempfile.TemporaryDirectory() as tmp:
            for name in MODEL_NAMES:
                with self.subTest(name=name):
                    model=StatisticalForecaster(StatisticalConfig(model=name,forecast_origin=2012),locations=self.locations)
                    report=run_forecast(model,tr,test,self.task)
                    self.assertEqual(model.fit_info['implementation'],'missing-aware extension')
                    self.assertEqual(report.metrics['n_scored'],len(test)-1)
                    self.assertTrue(np.isfinite(report.predictions.prediction).all())
                    self.assertEqual(model.fit_info['n_observed'],tr[self.task.target].notna().sum())
                    save_forecast_results(report,output_root=tmp,model_name=name,task=self.task,run_config={'train_through':2012})
            self.assertEqual(len(discover_runs(tmp)),5)
    def test_climatology_and_no_target(self):
        cfg=StatisticalConfig(model='Gompertz',environment_columns=('tas',))
        a=StatisticalForecaster(cfg,environment_table=self.env).fit(self.train,self.task)
        future=self.test.drop(columns=self.task.target); p=a.predict(future)
        a.environment_table.loc[a.environment_table.year>2012,'tas']=1e6
        np.testing.assert_array_equal(p.prediction,a.predict(future).prediction)
        with self.assertRaises(ValueError): a.predict(self.test)
        with self.assertRaises(ValueError): StatisticalForecaster(StatisticalConfig(missing='error')).fit(self.train[self.train.year!=2001],self.task)

if __name__=='__main__': unittest.main()
