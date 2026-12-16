"""Recompute descriptive coefficient stability without empirical image arrays."""
import argparse,json
from pathlib import Path
from selector_experiment import ROOT,OPS,geometry
import numpy as np
from scipy.optimize import nnls

def audit():
    manifest=json.loads((ROOT/'subset_manifest.json').read_text());records=[json.loads(p.read_text()) for p in sorted((ROOT/'calibration_replay/records').glob('*.json'))]
    rng=np.random.default_rng(20261127);result={}
    for op in OPS:
        x=[];y=[]
        for r in records:
            shape=next(m['shape'] for m in manifest if m['dataset']==r['dataset'])
            x.append(geometry(shape,r['configuration'],op)[0]);y.append(np.median([v['total_s'] for v in r['rows'] if v['operation']==op]))
        x=np.asarray(x);y=np.asarray(y);samples=[]
        for _ in range(500):
            ids=rng.integers(0,len(x),len(x));samples.append(nnls(x[ids],y[ids])[0])
        result[op]={'design_rank':int(np.linalg.matrix_rank(x)),'number_of_columns':4,'condition_number':float(np.linalg.cond(x)),'coefficient_order':['intercept','chunks','nominal_decoded_MB','output_MB'],'bootstrap_whole_calibration_configuration_percentiles_2_5_50_97_5':np.quantile(samples,[.025,.5,.975],axis=0).tolist(),'interpretation':'Descriptive resampling of 12 calibration dataset/configuration pairs; correlated geometry and constant per-operation output can make coefficients non-identifiable. Not independent-scene uncertainty.'}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    with args.output.open('x') as f:json.dump(audit(),f,indent=2,allow_nan=False)
    print(args.output)
