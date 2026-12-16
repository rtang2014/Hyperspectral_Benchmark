"""Retrospective cost accounting from immutable 2026-11-23 pilot evidence.

No timings are collected and no fitted model or selected recommendation is changed.
"""
import csv, hashlib, itertools, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / 'current_study'
OPS = ['overview', 'region', 'plane', 'scroll', 'spectra', 'sam']
PROFILES = {'display':[.4,.3,.1,.15,.04,.01], 'spectral':[.02,.03,.1,.1,.65,.1], 'analysis':[.01,.01,.01,.02,.05,.9], 'mixed':[1/6]*6}
TRAIN = {f'c{i}_d{d}' for i in (0,4,8) for d in (0,2)}
NAMES = ['Beef','Canola','Geo','Beef_reshape','IndianPine']

def geometry(shape, config, op):
    c,h,w=shape
    wanted=4 if op=='overview' else (2 if op=='region' else 0)
    level=min(config['depth'],wanted);scale=2**level;step=2**(wanted-level)
    if op=='overview':keys=[(0,slice(0,math.ceil(h/scale),step),slice(0,math.ceil(w/scale),step))]
    elif op=='region':keys=[(c//2,slice(16//scale,112//scale,step),slice(32//scale,224//scale,step))]
    elif op=='plane':keys=[(v,slice(None),slice(None)) for v in (0,c-1)]
    elif op=='scroll':keys=[(v,slice(None),slice(None)) for v in range(8)]
    elif op=='spectra':keys=[(slice(None),31,63),(slice(None),slice(31,41),slice(63,73)),(slice(None),slice(31,51),slice(63,83))]
    else:keys=[(slice(None),slice(None),slice(None))]
    dims=(shape[0],math.ceil(shape[1]/scale),math.ceil(shape[2]/scale))
    chunks=tuple(min(n,max(8,k//scale) if ax else k) for ax,(k,n) in enumerate(zip(config['chunks'],dims)))
    count=0;output=0
    for key in keys:
        counts=[];size=1
        for k,n,chunk in zip(key,dims,chunks):
            indices=range(*k.indices(n)) if isinstance(k,slice) else [k]
            counts.append(len({v//chunk for v in indices}));size*=len(indices)
        count+=math.prod(counts);output+=size*8
    return [1.,count,count*math.prod(chunks)*8/1e6,output/1e6]

def summary(rows):
    if not rows:return {'n':0}
    out={'n':len(rows)}
    for k in ['runtime_ratio_21','objective_ratio_21','objective_ratio_27','runtime_ratio_27','deployment_ratio_21','deployment_reused_ratio_21','selector_deployment_s','selector_shared5_s','selector_reused_s','baseline_s','net_full_s','net_shared5_s','net_reused_s','break_even_full_operations','break_even_shared5_operations','break_even_reused_operations']:
        vals=[r[k] for r in rows if r.get(k) is not None]
        out[k+'_median']=float(np.median(vals)) if vals else None
        out[k+'_min']=min(vals) if vals else None
        out[k+'_max']=max(vals) if vals else None
    for k in ['net_full_s','net_shared5_s','net_reused_s']:
        out[k+'_positive']=sum(r[k]>1e-12 for r in rows)
        out[k+'_zero']=sum(abs(r[k])<=1e-12 for r in rows)
        out[k+'_negative']=sum(r[k]<-1e-12 for r in rows)
    out['no_break_even_full']=sum(r['break_even_full_operations'] is None for r in rows)
    out['no_break_even_reused']=sum(r['break_even_reused_operations'] is None for r in rows)
    return out

def main():
    result=json.loads((SRC/'selector_results.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((SRC/'records').glob('*.json'))]
    table={(r['dataset'],r['configuration']['id']):r for r in records}
    configs={r['configuration']['id']:r['configuration'] for r in records}
    estimates=json.loads((SRC/'resource_estimates.json').read_text())
    bykey=defaultdict(list)
    for r in csv.DictReader((SRC/'paired_validation.csv').open()):bykey[r['dataset'],r['configuration'],r['operation']].append(float(r['total_s']))
    med={k:float(np.median(v)) for k,v in bykey.items()}
    manifest={m['dataset']:m for m in json.loads((SRC/'subset_manifest.json').read_text())}
    shapes={n:manifest[n]['shape'] for n in NAMES}
    sizes={n:manifest[n]['logical_bytes'] for n in NAMES}
    calibration=result['calibration_full_wall_s'];sampling=result['compression_sampling_s_all_135']/5;ranking=result['ranking_s_all_profiles']/80
    online=sampling+ranking
    rows=[];scenario_rows=[]
    def payoff(overhead,saving):
        if saving>0:return math.ceil(max(0,overhead)/saving)
        # A one-time build advantage with equal operation time remains positive indefinitely.
        if saving==0 and overhead<=0:return 0
        return None
    for d in result['decisions']:
        base={k:d[k] for k in ['dataset','profile','horizon','budget_fraction','status']}
        if d['status']!='selected':scenario_rows.append(base);continue
        name=d['dataset'];h=d['horizon'];weights=PROFILES[d['profile']]
        runtime=lambda i:sum(w*med[name,i,op] for w,op in zip(weights,OPS))
        build=lambda i:table[name,i]['build_s']
        total=lambda i:build(i)+h*runtime(i)
        feasible=lambda i:table[name,i]['stored_bytes']<=sizes[name]*d['budget_fraction'] and table[name,i]['peak_rss_bytes']<=512*1024**2
        pool21=[i for i in configs if i not in TRAIN and feasible(i)]
        pool27=[i for i in configs if feasible(i)]
        # Original geometry policy uses predicted feasibility, not measured feasibility.
        def est(i):
            if isinstance(estimates,list):return next(x for x in estimates if x.get('dataset')==name and x.get('configuration')==i)
            if name in estimates:return estimates[name][i]
            return estimates[name+'|'+i]
        epool=[i for i in configs if i not in TRAIN and est(i)['estimated_bytes']<=sizes[name]*d['budget_fraction'] and est(i)['estimated_memory_bytes']<=512*1024**2]
        geo=min(epool,key=lambda i:(geometry(shapes[name],configs[i],'plane')[1],configs[i]['depth'],i))
        rec=d['recommended'];best21=min(pool21,key=total);best27=min(pool27,key=total)
        assert best21==d['best_tested_feasible']
        assert abs(total(rec)-d['measured_total_s'])<1e-12
        assert abs(total(rec)/total(best21)-d['recommended_over_best'])<1e-12
        assert abs(total(geo)/total(best21)-d['geometry_over_best'])<1e-12
        scenario={**base,'recommended':rec,'geometry':geo,'fixed_feasible':feasible('c4_d4'),'geometry_feasible':feasible(geo),'runtime_ratio_21':runtime(rec)/min(map(runtime,pool21)),'objective_ratio_21':total(rec)/total(best21),'runtime_ratio_27':runtime(rec)/min(map(runtime,pool27)),'objective_ratio_27':total(rec)/total(best27),'best_objective_21':best21,'best_objective_27':best27,'selector_build_s':build(rec),'selector_runtime_per_operation_s':runtime(rec),'selector_core_s':total(rec),'selector_deployment_s':total(rec)+calibration+online,'selector_shared5_s':total(rec)+calibration/5+online,'selector_reused_s':total(rec)+online,'deployment_ratio_21':(total(rec)+calibration+online)/total(best21),'deployment_reused_ratio_21':(total(rec)+online)/total(best21)}
        assert abs(scenario['selector_deployment_s']-d['deployment_total_with_calibration_s'])<1e-12
        scenario_rows.append(scenario)
        for policy,i in [('fixed','c4_d4'),('geometry',geo)]:
            if not feasible(i):continue
            baseline=total(i);saving=runtime(i)-runtime(rec)
            full_overhead=calibration+online+build(rec)-build(i)
            reused_overhead=online+build(rec)-build(i)
            rows.append({**scenario,'baseline_policy':policy,'baseline_configuration':i,'baseline_build_s':build(i),'baseline_runtime_per_operation_s':runtime(i),'baseline_s':baseline,'net_full_s':baseline-scenario['selector_deployment_s'],'net_shared5_s':baseline-scenario['selector_shared5_s'],'net_reused_s':baseline-scenario['selector_reused_s'],'break_even_full_operations':payoff(full_overhead,saving),'break_even_shared5_operations':payoff(reused_overhead+calibration/5,saving),'break_even_reused_operations':payoff(reused_overhead,saving),'per_operation_saving_s':saving})
    def write_csv(name,rs):
        keys=list(dict.fromkeys(k for r in rs for k in r))
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rs)
    write_csv('deployment_scenarios.csv',scenario_rows);write_csv('matched_deployment_comparisons.csv',rows)
    selected=[r for r in scenario_rows if r['status']=='selected']
    metrics=['runtime_ratio_21','objective_ratio_21','runtime_ratio_27','objective_ratio_27','deployment_ratio_21','deployment_reused_ratio_21']
    agg=lambda rs:{'n':len(rs),**{k:{'median':float(np.median([r[k] for r in rs])),'min':min(r[k] for r in rs),'max':max(r[k] for r in rs)} for k in metrics}}
    report={'method':{'analysis':'Retrospective arithmetic reanalysis of fixed original measured timings and selections; no new measurements.','calibration_s':calibration,'sampling_per_dataset_s':sampling,'ranking_per_scenario_s':ranking,'online_per_scenario_s':online,'sampling_all_135_s':result['compression_sampling_s_all_135'],'ranking_all_80_s':result['ranking_s_all_profiles'],'sampling_allocation':'Recorded sampling wall time for all 135 configurations divided by five datasets, including six calibration configurations per input.','ranking_allocation':'Recorded ranking wall time for all 80 scenarios divided by 80, including eight no-feasible cases.','baseline_cost':'One recorded construction plus same horizon and same workload frequencies, with zero preparation overhead charged to baseline. Both policies evaluated on each matched scenario.','reuse':'Amortized calibration-only reuse limit (zero marginal calibration cost per further dataset); input-specific sampling and scenario ranking retained. This is a cost accounting case, not measured cross-dataset transfer.','break_even':'Smallest integer h satisfying overhead <= h*(baseline recurring time-selector recurring time) when recurring saving is positive. Null denotes no sustained payback; equal recurring time and nonpositive overhead returns zero. Ranking overhead included (original break-even field omitted it).','candidate_pools':'21 complete configurations held out from calibration, versus all 27 measured configurations. Feasibility uses stored bytes and recorded lifecycle peak RSS at the original storage and memory budgets.','independence':'80 scenarios from five inputs, including one same-value reshape; scenarios are not independent datasets.'},'selected':agg(selected),'by_dataset':{n:agg([r for r in selected if r['dataset']==n]) for n in NAMES},'policies':{},'prediction_errors':[r for r in result['prediction_errors'] if r['dataset'] in ['Geo','IndianPine']]}
    for policy in ['fixed','geometry']:
        rs=[r for r in rows if r['baseline_policy']==policy]
        report['policies'][policy]={'all':summary(rs),'by_profile':{p:summary([r for r in rs if r['profile']==p]) for p in PROFILES},'by_horizon':{str(h):summary([r for r in rs if r['horizon']==h]) for h in [100,10000]},'by_profile_horizon':{f'{p}_{h}':summary([r for r in rs if r['profile']==p and r['horizon']==h]) for p in PROFILES for h in [100,10000]},'by_dataset':{n:summary([r for r in rs if r['dataset']==n]) for n in NAMES}}
    report['matched_policy_runtime_objective_ratios']={}
    for policy in ['fixed','geometry']:
        rs=[r for r in rows if r['baseline_policy']==policy]
        report['matched_policy_runtime_objective_ratios'][policy]={'n':len(rs),'selector_runtime_ratio_median':float(np.median([r['runtime_ratio_21'] for r in rs])),'baseline_runtime_ratio_median':float(np.median([r['baseline_runtime_per_operation_s']/(r['selector_runtime_per_operation_s']/r['runtime_ratio_21']) for r in rs])),'selector_objective_ratio_median':float(np.median([r['objective_ratio_21'] for r in rs])),'baseline_objective_ratio_median':float(np.median([r['baseline_s']/(r['selector_core_s']/r['objective_ratio_21']) for r in rs]))}
    (OUT/'cost_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
