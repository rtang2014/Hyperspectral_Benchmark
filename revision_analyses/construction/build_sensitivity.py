import json,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'current_study';OUT=Path(__file__).resolve().parent
r=json.loads((SRC/'selector_results.json').read_text());s=json.loads((OUT/'repeat_builds_summary.json').read_text());build={(x['dataset'],x['configuration']):x for x in s['summaries']}
ops=['overview','region','plane','scroll','spectra','sam'];profiles={'display':[.4,.3,.1,.15,.04,.01],'spectral':[.02,.03,.1,.1,.65,.1],'analysis':[.01,.01,.01,.02,.05,.9],'mixed':[1/6]*6};tim={}
for x in csv.DictReader((SRC/'paired_validation.csv').open()):tim.setdefault((x['dataset'],x['configuration'],x['operation']),[]).append(float(x['total_s']))
med={k:float(np.median(v))for k,v in tim.items()};cases=[]
for d in r['decisions']:
 if d['status']!='selected' or d['fixed_default_over_best'] is None:continue
 name=d['dataset'];cid=d['recommended'];N=d['horizon'];w=profiles[d['profile']]
 work_fixed=sum(a*med[name,'c4_d4',op]for a,op in zip(w,ops));work_rec=sum(a*med[name,cid,op]for a,op in zip(w,ops));delta=N*(work_fixed-work_rec)
 rec=build[name,cid];fixed=build[name,'c4_d4'];old_fixed=json.loads((SRC/'records'/f'{name}_c4_d4.json').read_text())['build_s'];old_rec=json.loads((SRC/'records'/f'{name}_{cid}.json').read_text())['build_s'];online=r['compression_sampling_s_all_135']/5+r['ranking_s_all_profiles']/80
 # positive savings = fixed total - rec total
 old=delta+old_fixed-old_rec;new=delta+fixed['median_s']-rec['median_s'];minimum=delta+fixed['min_s']-rec['max_s'];maximum=delta+fixed['max_s']-rec['min_s']
 if cid=='c4_d4':minimum=maximum=0.0
 cases.append({'dataset':name,'profile':d['profile'],'horizon':N,'budget_fraction':d['budget_fraction'],'recommended':cid,'original_gross_saving_s':old,'repeat_median_gross_saving_s':new,'repeat_min_saving_s':minimum,'repeat_max_saving_s':maximum,'repeat_reused_calibration_net_s':new-online,'repeat_full_calibration_net_s':new-online-r['calibration_full_wall_s'],'original_reused_calibration_net_s':old-online,'original_full_calibration_net_s':old-online-r['calibration_full_wall_s'],'old_gross_positive':old>0,'repeat_gross_positive':new>0,'range_crosses_zero':minimum<0<maximum})
summary={'matched_scenarios':len(cases),'original_reused_calibration_benefits':sum(x['original_reused_calibration_net_s']>0 for x in cases),'reused_benefit_sign_changes':sum((x['original_reused_calibration_net_s']>0)!=(x['repeat_reused_calibration_net_s']>0)for x in cases),'reused_ranges_cross_zero':sum(x['repeat_min_saving_s']-online<0<x['repeat_max_saving_s']-online for x in cases),'original_gross_benefits':sum(x['old_gross_positive']for x in cases),'repeat_gross_benefits':sum(x['repeat_gross_positive']for x in cases),'benefit_sign_changes':sum(x['old_gross_positive']!=x['repeat_gross_positive']for x in cases),'ranges_cross_zero':sum(x['range_crosses_zero']for x in cases),'repeat_reused_calibration_benefits':sum(x['repeat_reused_calibration_net_s']>0 for x in cases),'repeat_full_calibration_benefits':sum(x['repeat_full_calibration_net_s']>0 for x in cases),'cases':cases}
(OUT/'build_sensitivity.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items()if k!='cases'},indent=2))
