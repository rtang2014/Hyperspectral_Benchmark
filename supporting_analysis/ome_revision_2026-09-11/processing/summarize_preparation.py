"""Descriptive build costs and same-session per-view amortization."""
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]

def main():
    builds=json.loads((ROOT/'processing/build_results.json').read_text())
    selections=json.loads((ROOT/'experiments/selection_results/summary.json').read_text())
    result={'formula':'ceil(median incremental build seconds / (median on-demand seconds - median stored seconds))',
            'scope':'Charge full levels1-4/all-channel build against repeated identical single-channel view. Costs exclude existing level0 creation and are from same September session/settings as view timings. Warm cache, no fsync. No universal amortization claim.',
            'datasets':{}}
    flat=[]
    for dataset in ('Beef','Canola','Geo'):
        rows=[r for r in builds['runs'] if r['dataset']==dataset]
        cost=median(r['incremental_build_wall_s'] for r in rows)
        entry={'incremental_build_median_s':cost,'incremental_build_range_s':[min(r['incremental_build_wall_s'] for r in rows),max(r['incremental_build_wall_s'] for r in rows)],
               'median_peak_rss_bytes':median(r['peak_rss_bytes'] for r in rows),
               'all_generated_values_exact':all(r['all_generated_values_exact'] for r in rows),
               'validated_values_per_run':rows[0]['validated_values'],'cases':{}}
        for case,s in selections['cases'].items():
            if s['dataset']!=dataset or s['experiment']!='multiscale':continue
            m=s['median_seconds']; one={}
            for baseline in ('full_plane_successive','chunk_aware_exact'):
                saving=m[baseline]-m['stored']
                views=math.ceil(cost/saving) if saving>0 else None
                one[baseline]={'median_saving_seconds_per_view':saving,'break_even_repeated_views':views}
                flat.append({'dataset':dataset,'case':case,'task':s['task'],'baseline':baseline,'build_median_s':cost,'ondemand_median_s':m[baseline],'stored_median_s':m['stored'],'saving_s':saving,'break_even_views':views})
            entry['cases'][case]=one
        for task in ('overview','viewport'):
            entry[task+'_amortization']={}
            for baseline in ('full_plane_successive','chunk_aware_exact'):
                counts=[r['break_even_views'] for r in flat if r['dataset']==dataset and r['task']==task and r['baseline']==baseline]
                finite=[n for n in counts if n is not None]
                entry[task+'_amortization'][baseline]={'selection_count':len(counts),'no_measured_saving_count':sum(n is None for n in counts),'median_views':median(finite) if finite else None,'range_views':[min(finite),max(finite)] if finite else None}
        result['datasets'][dataset]=entry
    (ROOT/'processing/preparation_amortization.json').write_text(json.dumps(result,indent=2)+'\n')
    with (ROOT/'processing/preparation_amortization.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    print(json.dumps({d:{k:v for k,v in e.items() if k!='cases'} for d,e in result['datasets'].items()},indent=2))

if __name__=='__main__':main()
