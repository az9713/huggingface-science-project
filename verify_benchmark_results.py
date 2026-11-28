"""Independently recalculate released scores and verify freeze/source integrity."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def main():
    import benchmark as b
    work=ROOT/'benchmark-results';out=work/'release'
    f=pd.read_csv(out/'predictions-and-missingness.csv')
    scores=pd.read_csv(out/'scores.csv')
    freeze=json.loads((work/'frozen-design.json').read_text())
    manifest=json.loads((out/'manifest.json').read_text())
    params=json.loads((out/'fitted-parameters.json').read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(ROOT/'benchmark.py')==freeze['code_sha256']==manifest['code_sha256']
    assert sha(ROOT/'benchmark-protocol.json')==freeze['protocol_sha256']==manifest['protocol_sha256']
    assert hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()==freeze['parameters_sha256']
    assert len(f)==1952 and not f.duplicated(['station','local_date']).any()
    assert f.groupby('split').size().to_dict()=={'test':976,'train':736,'validation':240}
    init=pd.to_datetime(f.init_utc,utc=True);valid=pd.to_datetime(f.valid_utc,utc=True)
    assert (valid-init).eq(pd.Timedelta(hours=24)).all()
    assert valid.dt.tz_convert('America/Los_Angeles').dt.hour.eq(17).all()
    old=pd.to_datetime(f.persistence_obs_time_utc,utc=True)
    assert (old.dropna()<=init[old.notna()]).all()
    train=f[f.split.eq('train') & f.obs_c.notna()]
    for source in ['gfs_bilinear_c','land_c']:
        for station,g in train.groupby('station'):
            residual=(g.obs_c-g[source]).to_numpy()
            assert np.isclose(residual.mean(),params['constants'][source][station]['mean'])
            assert np.isclose(np.median(residual),params['constants'][source][station]['median'])
    for r in scores.itertuples():
        q=f[f.split.eq(r.split)].dropna(subset=['obs_c',b.METHODS[r.method]])
        e=(q[b.METHODS[r.method]]-q.obs_c).to_numpy()
        assert len(e)==r.n
        assert np.isclose(np.abs(e).mean(),r.mae_c)
        assert np.isclose(np.sqrt(np.mean(e**2)),r.rmse_c)
        assert np.isclose(e.mean(),r.bias_c)
    verified=0
    for source in manifest['source_receipts']:
        if 'sha256' not in source:continue
        key=hashlib.sha256(json.dumps([source['url'],source['byte_range_exclusive']]).encode()).hexdigest()
        assert sha(work/'raw-cache'/(key+'.bin'))==source['sha256']
        if source['url'].endswith('.idx'):
            lines=(work/'raw-cache'/(key+'.bin')).read_text(encoding='ascii').splitlines()
            labels=[v[0] for v in b.FIELDS.values()] if 'noaa-gfs' in source['url'] else [':TMP:2 m above ground:']
            for label in labels:
                hits=[line for line in lines if label in line]
                assert len(hits)==1 and ':24 hour fcst:' in hits[0], (source['url'],label,hits)
        verified+=1
    test_source_times=[pd.Timestamp(s['retrieved_utc']) for s in manifest['source_receipts'] if 'retrieved_utc' in s and (('2025' in s['url']))]
    assert test_source_times and min(test_source_times)>pd.Timestamp(freeze['frozen_utc'])
    receipt={'status':'passed','expected_rows':len(f),'matched_rows':int(f.obs_c.notna().sum()),'scores_recalculated':len(scores),'raw_source_receipts_checked':verified,
        'freeze_precedes_2025_source_retrieval':True,'frozen_code_protocol_and_parameters':'verified','persistence_has_no_future_observations':True,
        'earliest_2025_source_retrieved_utc':min(test_source_times).isoformat(),'design_frozen_utc':freeze['frozen_utc']}
    receipt_path=ROOT/'benchmark-evidence/results-verification.json'
    receipt_path.parent.mkdir(parents=True,exist_ok=True)
    receipt_path.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
