"""Focused tests of the scientific and native-call safety changes."""
import threading
import time
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import benchmark as b


def frame():
    rows=[]
    for day,split in [("2024-07-01","train"),("2024-07-02","train"),("2024-07-03","train"),("2024-09-01","validation"),("2025-07-01","test")]:
        for i,s in enumerate(sorted(b.GROUP)):
            offset = 100 if split=="test" else (30 if split=="validation" else (9 if day.endswith("03") else 0))
            rows.append(dict(station=s,split=split,local_date=day,obs_c=20+i+offset,gfs_bilinear_c=20+i,land_c=21+i,
                gfs_land_weight=.5,gfs_u=2.,gfs_v=3.,gfs_rh=70.,station_elevation_m=10.,gfs_elevation_m=110.))
    return pd.DataFrame(rows)


class BenchmarkTests(unittest.TestCase):
    def test_train_only_mean_and_median(self):
        f=frame();p=b.fit_models(f)
        s=sorted(b.GROUP)[0]
        self.assertEqual(p['constants']['gfs_bilinear_c'][s]['mean'],3)
        self.assertEqual(p['constants']['gfs_bilinear_c'][s]['median'],0)
        f.loc[f.split.ne('train'),'obs_c']=-9000
        self.assertEqual(p,b.fit_models(f))
        pred=b.predict(f,p)
        self.assertTrue(np.allclose(pred.bilinear_median_c,pred.gfs_bilinear_c))

    def test_selection_ignores_test(self):
        f=b.predict(frame(),b.fit_models(frame()))
        protocol={'simple_selection_candidates':['Bilinear','Land-aware']}
        first=b.select_models(f,protocol)
        f.loc[f.split.eq('test'),'obs_c']=-1e6
        self.assertEqual(first,b.select_models(f,protocol))

    def test_land_renormalization_and_fallback(self):
        fields={name:np.zeros((721,1440)) for name in b.FIELDS}
        fields['temperature'][:]=280
        fields['elevation'][:]=100
        fields['land'][:]=0
        # At lat 37.625, lon -122.375 all four weights are .25.
        fields['temperature'][209,950]=300;fields['land'][209,950]=1
        stations=pd.DataFrame({'station':['SFO'],'lat':[37.625],'lon':[-122.375]})
        result=b.sample_forecast(fields,stations).iloc[0]
        self.assertAlmostEqual(result.gfs_bilinear_c,285-273.15)
        self.assertAlmostEqual(result.land_c,300-273.15)
        self.assertEqual(result.land_fallback_km,0)
        fields['land'][209,950]=0
        fields['land'][208,950]=1;fields['temperature'][208,950]=290
        result=b.sample_forecast(fields,stations).iloc[0]
        self.assertAlmostEqual(result.land_c,290-273.15)
        self.assertGreater(result.land_fallback_km,0)

    def test_paired_blocks_preserve_constant_loss_difference(self):
        f=pd.DataFrame({'local_date':np.repeat(pd.date_range('2025-06-01',periods=60).strftime('%Y-%m-%d'),8),
            'obs_c':0.,'candidate':1.,'reference':3.})
        for n in (3,7,14):
            point,lo,hi,count=b.block_interval(f,['2025-06-01','2025-07-30'],'candidate','reference',n,500)
            self.assertEqual((point,lo,hi,count),(-2.,-2.,-2.,480))

    def test_native_handle_lifetime_is_serialized(self):
        active=0;peak=0;lock=threading.Lock()
        def create(body):
            nonlocal active,peak
            with lock:active+=1;peak=max(peak,active)
            time.sleep(.01);return object()
        def release(message):
            nonlocal active
            with lock:active-=1
        def get(message,key):
            if key=='shortName':return '2t'
            if key=='units':return 'K'
            return dict(zip(b.GRID_KEYS,b.GRID))[key]
        with patch.object(b.ec,'codes_new_from_message',side_effect=create),patch.object(b.ec,'codes_release',side_effect=release),patch.object(b.ec,'codes_get',side_effect=get),patch.object(b.ec,'codes_get_values',return_value=np.zeros(721*1440)),patch.object(b,'validate_time'):
            with b.ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda _:b.decode_global(b'',None,'2t','K'),range(12)))
        self.assertEqual(peak,1);self.assertEqual(active,0)

    def test_training_fingerprint_is_order_independent(self):
        f=frame();self.assertEqual(b.training_hash(f),b.training_hash(f.iloc[::-1].reindex(columns=list(f.columns)[::-1])))


if __name__=='__main__':unittest.main()
