"""Plot the three scientific result figures from released measurements and model."""
import argparse,csv,json
from pathlib import Path
from selector_experiment import ROOT,CONFIGS,TRAIN,OPS,geometry
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(output):
    output.mkdir(exist_ok=False)
    r=json.loads((ROOT/'selector_results.json').read_text());records=[json.loads(p.read_text()) for p in (ROOT/'records').glob('*.json')];rows=list(csv.DictReader((ROOT/'paired_validation.csv').open()));manifest=json.loads((ROOT/'subset_manifest.json').read_text())
    times={}
    for row in rows:times.setdefault((row['dataset'],row['configuration'],row['operation']),[]).append(float(row['total_s']))
    times={k:float(np.median(v)) for k,v in times.items()}
    fig,ax=plt.subplots(figsize=(6.4,3.6))
    for depth in (0,2,4):
        group=[x for x in records if x['dataset']=='IndianPine' and x['configuration']['depth']==depth]
        ax.scatter([x['stored_bytes']/1e6 for x in group],[times['IndianPine',x['configuration']['id'],'overview']*1000 for x in group],label=f'maximum level {depth}')
    ax.set(xlabel='Measured stored size (MB)',ylabel='Overview median (ms)',title='Independent Indian Pine subset');ax.legend();fig.tight_layout();fig.savefig(output/'tradeoffs.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,3.6))
    configs=[c for c in CONFIGS if c['id'] not in TRAIN]
    for op in OPS:
        actual=[];pred=[]
        for name in ('Geo','IndianPine'):
            shape=next(m['shape'] for m in manifest if m['dataset']==name)
            for c in configs:
                actual.append(times[name,c['id'],op]*1000);pred.append(max(1e-8,float(np.dot(geometry(shape,c,op)[0],r['coefficients'][op])))*1000)
        ax.scatter(actual,pred,s=12,label=op,alpha=.7)
    lo,hi=min(ax.get_xlim()[0],ax.get_ylim()[0]),max(ax.get_xlim()[1],ax.get_ylim()[1]);lo=max(lo,.001)
    ax.plot([lo,hi],[lo,hi],'k--',linewidth=.8);ax.set(xscale='log',yscale='log',xlabel='Measured total median (ms)',ylabel='Predicted total (ms)');ax.legend(ncol=3,fontsize=7);fig.tight_layout();fig.savefig(output/'prediction.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.4,3.6));names=[x['dataset'] for x in r['recommendation_summary']];med=[x['median_runtime_ratio'] for x in r['recommendation_summary']]
    ax.bar(names,med);ax.axhline(1,color='black',linestyle='--');ax.set(ylabel='Recommended / best tested runtime',title='Median across selected profiles budgets and horizons');ax.tick_params(axis='x',rotation=20);fig.tight_layout();fig.savefig(output/'recommendation.png',dpi=220);plt.close(fig)
    print(output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args();main(args.output_dir)
