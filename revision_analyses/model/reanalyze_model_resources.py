"""Post hoc sensitivity analyses using frozen calibration and existing measured controls.
Does not rerun benchmarks, fit validation outcomes, or modify source evidence.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,csv,json,math,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2]/'current_study'
sys.path.insert(0,str(ROOT))
from selector_experiment import CONFIGS,TRAIN,PROFILES,OPS,geometry
OUT=Path(__file__).resolve().parent
NAMES=['Beef','Canola','Geo','Beef_reshape','IndianPine']
manifest={d['dataset']:d for d in json.loads((ROOT/'subset_manifest.json').read_text())}
records=[json.loads(p.read_text()) for p in sorted((ROOT/'records').glob('*.json'))]
table={(r['dataset'],r['configuration']['id']):r for r in records}
train=[json.loads(p.read_text()) for p in sorted((ROOT/'calibration_replay/records').glob('*.json'))]
resource={(r['dataset'],r['configuration']):r for r in json.loads((ROOT/'resource_estimates.json').read_text())}
saved=json.loads((ROOT/'selector_results.json').read_text())
raw=defaultdict(list)
for r in csv.DictReader((ROOT/'paired_validation.csv').open()): raw[r['dataset'],r['configuration'],r['operation']].append(float(r['total_s']))
measured={k:float(np.median(v)) for k,v in raw.items()}
config={c['id']:c for c in CONFIGS};pool=[c for c in CONFIGS if c['id'] not in TRAIN]
assert len(pool)==21 and len(records)==135 and len(train)==12 and all(len(v)==20 for v in raw.values())

def dump(name,x): (OUT/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def writecsv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def med(x): return float(np.median(x)) if len(x) else None

def buildfeatures(c,shape):
    count=0;dense=0
    for level in range(c['depth']+1):
        s=2**level;dims=(shape[0],math.ceil(shape[1]/s),math.ceil(shape[2]/s))
        chunks=tuple(min(n,cc if i==0 else max(8,cc//s)) for i,(n,cc) in enumerate(zip(dims,c['chunks'])))
        number=math.prod(math.ceil(n/cc) for n,cc in zip(dims,chunks));count+=number;dense+=number*math.prod(chunks)*8
    return np.array([1,count,dense/1e6])

pred={};models={};errors=[]
for op in OPS:
    x=np.array([geometry(manifest[r['dataset']]['shape'],r['configuration'],op)[0] for r in train]);y=np.array([np.median([v['total_s'] for v in r['rows'] if v['operation']==op]) for r in train])
    cols=[0,1] if op=='sam' else [0,1,2]
    reduced=x[:,cols];assert np.linalg.matrix_rank(reduced)==len(cols)
    beta,_=nnls(reduced,y);full=np.zeros(4);full[cols]=beta
    orig=np.array(saved['coefficients'][op]);refit,_=nnls(x,y)
    assert np.allclose(orig,refit,rtol=1e-7,atol=1e-10)
    models[op]={'original_columns':['intercept','chunk_intersections','nominal_decoded_MB','output_MB'],'original_rank':int(np.linalg.matrix_rank(x)),'reduced_column_indices':cols,'reduced_rank':int(np.linalg.matrix_rank(reduced)),'reduced_coefficients':beta.tolist(),'original_coefficients':orig.tolist(),'calibration_max_abs_prediction_difference_s':float(np.max(np.abs(x@orig-reduced@beta))),'calibration_rmse_original_s':float(np.sqrt(np.mean((x@orig-y)**2))),'calibration_rmse_reduced_s':float(np.sqrt(np.mean((reduced@beta-y)**2)))}
    for name in NAMES:
        for c in CONFIGS:
            g=np.array(geometry(manifest[name]['shape'],c,op)[0])
            pred['original',name,c['id'],op]=max(1e-8,float(g@orig));pred['reduced',name,c['id'],op]=max(1e-8,float(g@full))
        for model in ('original','reduced'):
            actual=np.array([measured[name,c['id'],op] for c in pool]);p=np.array([pred[model,name,c['id'],op] for c in pool]);rho=float(spearmanr(actual,p).statistic)
            errors.append({'dataset':name,'operation':op,'model':model,'mape':float(np.mean(np.abs(p-actual)/actual)),'spearman':rho if np.isfinite(rho) else None})

buildbeta=np.array(saved['build_coefficients'])
buildpred={(n,c['id']):max(0.,float(buildfeatures(c,manifest[n]['shape'])@buildbeta)) for n in NAMES for c in CONFIGS}

def feasible(name,fraction,memory,predicted):
    sb=manifest[name]['logical_bytes']*fraction;mb=memory*1024**2
    if predicted:return [c for c in pool if resource[name,c['id']]['estimated_bytes']<=sb and resource[name,c['id']]['estimated_memory_bytes']<=mb]
    return [c for c in pool if table[name,c['id']]['stored_bytes']<=sb and table[name,c['id']]['peak_rss_bytes']<=mb]
def runtime(name,c,w):return sum(a*measured[name,c['id'],op] for a,op in zip(w,OPS))
def actual(name,c,w,h):return table[name,c['id']]['build_s']+h*runtime(name,c,w)

decisions=[]
for name in NAMES:
    for profile,w in PROFILES.items():
        for h in (100,10000):
            for fraction in (.5,1.5):
                p=feasible(name,fraction,512,True);a=feasible(name,fraction,512,False)
                base={'dataset':name,'profile':profile,'horizon':h,'storage_fraction':fraction,'predicted_feasible_count':len(p),'measured_feasible_count':len(a)}
                if not p or not a:
                    decisions.append({**base,'status':'no feasible candidate'});continue
                best=min(a,key=lambda c:actual(name,c,w,h));best_rt=min(a,key=lambda c:runtime(name,c,w))
                d={**base,'status':'selected','best_objective_configuration':best['id'],'best_runtime_configuration':best_rt['id']}
                for label,model,weights in [('original','original',w),('reduced','reduced',w),('equal','original',[1/6]*6)]:
                    rec=min(p,key=lambda c:buildpred[name,c['id']]+h*sum(q*pred[model,name,c['id'],op] for q,op in zip(weights,OPS)))
                    d[label+'_configuration']=rec['id'];d[label+'_objective_ratio']=actual(name,rec,w,h)/actual(name,best,w,h);d[label+'_runtime_ratio']=runtime(name,rec,w)/runtime(name,best_rt,w);d[label+'_objective_s']=actual(name,rec,w,h);d[label+'_resource_violation']=rec not in a
                decisions.append(d)
selected=[d for d in decisions if d['status']=='selected']
# Verify the reference replay exactly recovers all released choices and objective ratios.
for d in decisions:
    s=next(v for v in saved['decisions'] if (v['dataset'],v['profile'],v['horizon'],v['budget_fraction'])==(d['dataset'],d['profile'],d['horizon'],d['storage_fraction']))
    assert d['status']==s['status']
    if d['status']=='selected': assert d['original_configuration']==s['recommended'] and abs(d['original_objective_ratio']-s['recommended_over_best'])<1e-10
summary={'scope':'Post hoc replay from recorded calibration and held-out measurements; no new timing or independent-scene validation. Policies evaluated on the same 72 selected scenarios and same 21 held-out configurations. Equal-frequency policy ranks with equal frequencies, evaluated under each declared workload. Reduced model chosen by structural rank, not validation error.','scenarios':80,'selected_scenarios':len(selected),'no_feasible':80-len(selected),'reduced_changed_recommendations':sum(d['original_configuration']!=d['reduced_configuration'] for d in selected),'equal_changed_recommendations':sum(d['original_configuration']!=d['equal_configuration'] for d in selected),'models':models}
summary['policy_summary']={label:{'median_objective_ratio':med([d[label+'_objective_ratio'] for d in selected]),'worst_objective_ratio':max(d[label+'_objective_ratio'] for d in selected),'median_runtime_ratio':med([d[label+'_runtime_ratio'] for d in selected]),'worst_runtime_ratio':max(d[label+'_runtime_ratio'] for d in selected),'resource_violations':sum(d[label+'_resource_violation'] for d in selected)} for label in ('original','reduced','equal')}
summary['paired_declared_vs_equal']={'declared_better':sum(d['original_objective_s']<d['equal_objective_s']-1e-12 for d in selected),'equal_better':sum(d['original_objective_s']>d['equal_objective_s']+1e-12 for d in selected),'same':sum(abs(d['original_objective_s']-d['equal_objective_s'])<=1e-12 for d in selected),'median_equal_over_declared_objective':med([d['equal_objective_s']/d['original_objective_s'] for d in selected])}
summary['by_profile']={p:{label:{'n':sum(d['profile']==p for d in selected),'objective_ratio_median':med([d[label+'_objective_ratio'] for d in selected if d['profile']==p]),'runtime_ratio_median':med([d[label+'_runtime_ratio'] for d in selected if d['profile']==p])} for label in ('original','reduced','equal')} for p in PROFILES}
summary['error_summary_by_dataset']={n:{model:{'median_operation_mape':med([r['mape'] for r in errors if r['dataset']==n and r['model']==model]),'median_operation_spearman':med([r['spearman'] for r in errors if r['dataset']==n and r['model']==model and r['spearman'] is not None])} for model in ('original','reduced')} for n in NAMES}

memory_rows=[];candidate_rows=[];memory_summary=[]
for mb in (144,160,192,208,256,272,512):
    for n in NAMES:
        for fraction in (.5,1.5):
            p=feasible(n,fraction,mb,True);a=feasible(n,fraction,mb,False)
            ps={c['id'] for c in p};acs={c['id'] for c in a}
            memory_rows.append({'memory_MiB':mb,'dataset':n,'storage_fraction':fraction,'predicted_feasible':len(p),'measured_feasible':len(a),'joint_false_admissions':len(ps-acs),'joint_false_exclusions':len(acs-ps),'correct_no_feasible':not p and not a,'false_no_feasible':not p and bool(a),'false_feasible':bool(p) and not a,'correct_feasible':bool(p) and bool(a)})
            for c in pool:
                r=resource[n,c['id']];t=table[n,c['id']];mem_pred=r['estimated_memory_bytes']<=mb*1024**2;mem_actual=t['peak_rss_bytes']<=mb*1024**2
                candidate_rows.append({'memory_MiB':mb,'dataset':n,'storage_fraction':fraction,'configuration':c['id'],'estimated_memory_MiB':r['estimated_memory_bytes']/1024**2,'measured_memory_MiB':t['peak_rss_bytes']/1024**2,'estimated_storage_MiB':r['estimated_bytes']/1024**2,'measured_storage_MiB':t['stored_bytes']/1024**2,'predicted_memory_feasible':mem_pred,'measured_memory_feasible':mem_actual,'memory_false_admission':mem_pred and not mem_actual,'memory_false_exclusion':mem_actual and not mem_pred,'predicted_joint_feasible':c['id'] in ps,'measured_joint_feasible':c['id'] in acs,'joint_false_admission':c['id'] in ps-acs,'joint_false_exclusion':c['id'] in acs-ps})
    rows=[r for r in memory_rows if r['memory_MiB']==mb];cr=[r for r in candidate_rows if r['memory_MiB']==mb]
    memory_summary.append({'memory_MiB':mb,'unique_dataset_storage_cases':len(rows),'candidate_budget_decisions':len(cr),'memory_false_admissions':sum(r['memory_false_admission'] for r in cr),'memory_false_exclusions':sum(r['memory_false_exclusion'] for r in cr),'joint_false_admissions':sum(r['joint_false_admissions'] for r in rows),'joint_false_exclusions':sum(r['joint_false_exclusions'] for r in rows),'correct_no_feasible':sum(r['correct_no_feasible'] for r in rows),'false_no_feasible':sum(r['false_no_feasible'] for r in rows),'false_feasible':sum(r['false_feasible'] for r in rows),'correct_feasible':sum(r['correct_feasible'] for r in rows),'scenario_multiplier_for_profiles_horizons':8})
resource_stats={}
for scope,rr in [('all135',list(resource.values())),('heldout105',[resource[n,c['id']] for n in NAMES for c in pool])]:
    resource_stats[scope]={'n':len(rr),'storage_estimate_over_measured_min_median_max':np.quantile([r['estimated_bytes']/r['measured_bytes'] for r in rr],[0,.5,1]).tolist(),'memory_estimate_over_measured_min_median_max':np.quantile([r['estimated_memory_bytes']/r['observed_lifecycle_peak_bytes'] for r in rr],[0,.5,1]).tolist(),'estimated_memory_MiB_min_max':np.quantile([r['estimated_memory_bytes']/1024**2 for r in rr],[0,1]).tolist(),'measured_memory_MiB_min_max':np.quantile([r['observed_lifecycle_peak_bytes']/1024**2 for r in rr],[0,1]).tolist(),'memory_underestimates':sum(r['estimated_memory_bytes']<r['observed_lifecycle_peak_bytes'] for r in rr),'storage_underestimates':sum(r['estimated_bytes']<r['measured_bytes'] for r in rr)}
writecsv('policy_decisions.csv',decisions);writecsv('prediction_errors.csv',errors);writecsv('memory_candidate_classification.csv',candidate_rows);writecsv('memory_cases.csv',memory_rows);writecsv('memory_summary.csv',memory_summary)
dump('model_policy_summary.json',summary);dump('memory_resource_summary.json',{'scope':'Post hoc threshold replay of 105 held-out dataset/configuration candidates at two original storage budgets. Peak RSS includes construction and validation, not per-operation memory. Counts below use unique dataset-storage cases (10 per memory budget) and 210 candidate-budget decisions, not duplicated across profiles/horizons. Each case corresponds to eight workload-horizon scenarios. No new memory measurements.','resource_statistics':resource_stats,'threshold_summary':memory_summary})
print(json.dumps(summary,indent=2));print(json.dumps({'resource_statistics':resource_stats,'threshold_summary':memory_summary},indent=2))

# Compact coefficient table used in the revision; derived from the same reduced fits.
writecsv('reduced_coefficients.csv',[{'operation':op,'rank':m['reduced_rank'],'columns':len(m['reduced_column_indices']),'intercept_s':m['reduced_coefficients'][0],'chunks_s_per_chunk':m['reduced_coefficients'][1],'decoded_s_per_MB':m['reduced_coefficients'][2] if len(m['reduced_coefficients'])>2 else None} for op,m in models.items()])
