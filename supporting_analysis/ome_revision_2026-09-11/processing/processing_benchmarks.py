"""Supplemental Geo reduction and fresh pyramid construction (revision 2026-09-11).

Run with the project SDK. Source stores are opened read-only. Timed children
are serialized. Construction is an incremental build of levels 1--4 from an
existing level 0; level 0 is hard-linked before timing, not re-encoded.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter, process_time
import importlib.metadata

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import zarr
import numcodecs.blosc

zarr.config.set({'async.concurrency': 4, 'threading.max_workers': 4})
numcodecs.blosc.set_nthreads(1)
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('OME_BENCH_DATA', './data'))
STORES = {'Beef':'Beef_fixed.ome.zarr','Canola':'canola.ome.zarr','Geo':'Geo.ome.zarr'}

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))

def discover(path):
    root=zarr.open_group(path,mode='r')
    meta=root.attrs['ome']['multiscales'][0]
    return root, [d['path'] for d in meta['datasets']], meta

def selections(shape, chunks):
    for starts in itertools.product(*(range(0,n,c) for n,c in zip(shape,chunks))):
        yield tuple(slice(s,min(s+c,n)) for s,c,n in zip(starts,chunks,shape))

def reduction(mode):
    start=perf_counter(); cpu=process_time()
    root, paths, meta=discover(DATA/STORES['Geo']); a=root[paths[0]]
    sums=np.zeros(a.shape[0],np.float64)
    nans=np.zeros(a.shape[0],np.int64)
    posinf=np.zeros_like(nans); neginf=np.zeros_like(nans)
    max_abs=0.; all_finite_integers=True
    max_block=0
    slices=selections(a.shape, a.chunks if mode=='spatial' else (a.chunks[0],*a.shape[1:]))
    for sel in slices:
        b=np.asarray(a[sel]); max_block=max(max_block,b.nbytes)
        nans[sel[0]]+=np.count_nonzero(np.isnan(b),axis=(1,2))
        posinf[sel[0]]+=np.count_nonzero(np.isposinf(b),axis=(1,2))
        neginf[sel[0]]+=np.count_nonzero(np.isneginf(b),axis=(1,2))
        if mode=='reference':
            # Full spatial planes, row reductions + correctly rounded fsum of
            # finite row sums: independent grouping from the spatial chunk sum.
            for j, plane in enumerate(b):
                rows=plane.sum(axis=1,dtype=np.float64)
                if np.isfinite(rows).all():
                    sums[sel[0].start+j]=math.fsum(rows)
                else:
                    sums[sel[0].start+j]=plane.sum(dtype=np.float64)
                valid=plane[np.isfinite(plane)]
                if valid.size:
                    max_abs=max(max_abs,float(np.max(np.abs(valid))))
                    all_finite_integers &= bool(np.equal(valid,np.trunc(valid)).all())
                del valid
        else:
            sums[sel[0]]+=b.sum(axis=(1,2),dtype=np.float64)
        del b
    means=sums/(a.shape[1]*a.shape[2])
    result={'mode':mode,'wall_s':perf_counter()-start,'cpu_s':process_time()-cpu,
            'peak_rss_bytes':rss(),'largest_materialized_block_bytes':max_block,
            'shape':list(a.shape),'chunks':list(a.chunks),'logical_bytes':a.nbytes,
            'mean_sha256':sha(means),'nan_count':int(nans.sum()),
            'positive_inf_count':int(posinf.sum()),'negative_inf_count':int(neginf.sum()),
            'nan_policy':'propagate; divide by total spatial sample count; no omission',
            'path_discovery_in_timing':True,'output_means':[None if not np.isfinite(x) else float(x) for x in means]}
    np.save(HERE/f'geo_{mode}_means.npy',means)
    if mode=='reference':
        result.update(all_finite_values_are_integers=all_finite_integers,
                      max_abs_finite_value=max_abs,
                      worst_case_absolute_plane_sum_bound=max_abs*a.shape[1]*a.shape[2],
                      integer_sum_exactness_sufficient_condition=bool(all_finite_integers and max_abs*a.shape[1]*a.shape[2]<2**53))
    return result

def nearest_map(n,m):
    # scipy.ndimage.zoom(grid_mode=True, order=0), as used by skimage.resize;
    # validated against the installed Scaler in the sensitivity experiments.
    return ((2*np.arange(m,dtype=np.int64)+1)*n)//(2*m)

def build(dataset,run):
    source,paths,meta=discover(DATA/STORES[dataset])
    target=HERE/'fresh_builds'/f'{dataset}_{run}.ome.zarr'
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    base=target/paths[0]; base.mkdir(parents=True)
    for p in (DATA/STORES[dataset]/paths[0]).rglob('*'):
        if not p.is_file(): continue
        dst=base/p.relative_to(DATA/STORES[dataset]/paths[0]); dst.parent.mkdir(parents=True,exist_ok=True)
        if p.name=='zarr.json': dst.write_bytes(p.read_bytes())
        else: os.link(p,dst)
    # Only metadata are copied; all lower level payloads are newly encoded.
    root_metadata=json.loads((DATA/STORES[dataset]/'zarr.json').read_text())
    start=perf_counter(); cpu=process_time()
    dump(target/'zarr.json',root_metadata)
    levels=[]
    for k in range(1,len(paths)):
        begin=perf_counter(); spec=source[paths[k]].metadata.to_dict()
        # Copy complete array configuration, not its existing payload.
        arrdir=target/paths[k]; arrdir.mkdir()
        dump(arrdir/'zarr.json',spec)
        prev=zarr.open_array(target/paths[k-1],mode='r')
        dest=zarr.open_array(arrdir,mode='r+')
        yi=nearest_map(prev.shape[1],dest.shape[1]); xi=nearest_map(prev.shape[2],dest.shape[2])
        largest=0
        for sel in selections(dest.shape,dest.chunks):
            b=np.asarray(prev.oindex[sel[0],yi[sel[1]],xi[sel[2]]])
            largest=max(largest,b.nbytes); dest[sel]=b; del b
        levels.append({'level':k,'shape':list(dest.shape),'chunks':list(dest.chunks),
                       'wall_s':perf_counter()-begin,'largest_output_block_bytes':largest})
    elapsed=perf_counter()-start
    result={'dataset':dataset,'run':run,'incremental_build_wall_s':elapsed,
            'cpu_s':process_time()-cpu,'peak_rss_bytes':rss(),'levels':levels,
            'scope':'fresh levels 1-4 from existing compressed level 0; base hardlinks prepared outside timer; metadata and every lower-level read/resample/compress/write included; no fsync',
            'cache_policy':'uncontrolled filesystem cache; sequential fresh stores; no cache eviction',
            'path':str(target)}
    # Validate every generated value, after timing, against retained levels.
    valid=True; checked=0
    for k in range(1,len(paths)):
        generated=zarr.open_array(target/paths[k],mode='r'); ref=source[paths[k]]
        for sel in selections(generated.shape,generated.chunks):
            x=np.asarray(generated[sel]); y=np.asarray(ref[sel]);
            valid &= bool(np.array_equal(x,y,equal_nan=True)); checked+=x.size
            if not valid: raise AssertionError((dataset,k,sel))
    result.update(all_generated_values_exact=valid,validated_values=checked,
                  newly_encoded_payload_bytes=sum(p.stat().st_size for k in range(1,len(paths)) for p in (target/paths[k]/'c').rglob('*') if p.is_file()))
    return result

def child(args):
    r=subprocess.run([sys.executable,str(Path(__file__).resolve()),*args],check=True,capture_output=True,text=True)
    return json.loads(r.stdout.splitlines()[-1])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--worker',choices=['spatial','slab','reference','build'])
    p.add_argument('--dataset',choices=list(STORES));p.add_argument('--run',type=int,default=0)
    p.add_argument('--suite',choices=['geo','build']); args=p.parse_args()
    if args.worker:
        print(json.dumps(build(args.dataset,args.run) if args.worker=='build' else reduction(args.worker),allow_nan=False));return
    env={'platform':platform.platform(),'python':sys.version,'executable':sys.executable,
         'versions':{n:importlib.metadata.version(n) for n in ('numpy','zarr','numcodecs','ome-zarr','scipy','scikit-image')},
         'thread_environment':{n:v for n,v in os.environ.items() if n.endswith('NUM_THREADS') or n=='VECLIB_MAXIMUM_THREADS'},
         'zarr_async_concurrency':4,'zarr_threading_max_workers':4,'blosc_threads':1}
    dump(HERE/'environment.json',env)
    if args.suite=='geo':
        print('Geo independent reference and full-store warmup',flush=True)
        reference=child(['--worker','reference']);dump(HERE/'geo_reference.json',reference)
        runs=[]
        for mode,run in [('slab',0),('spatial',0),('spatial',1),('slab',1),('slab',2),('spatial',2)]:
            print(f'Geo {mode} run {run+1}',flush=True)
            r=child(['--worker',mode]);r['run']=run
            observed=np.load(HERE/f'geo_{mode}_means.npy');ref=np.load(HERE/'geo_reference_means.npy')
            finite=np.isfinite(ref)&np.isfinite(observed)
            r['reference_allclose_rtol1e-12_atol1e-12']=bool(np.allclose(observed,ref,rtol=1e-12,atol=1e-12,equal_nan=True))
            r['reference_exact_equal']=bool(np.array_equal(observed,ref,equal_nan=True))
            r['max_absolute_mean_error']=float(np.max(np.abs(observed[finite]-ref[finite]))) if finite.any() else None
            if not r['reference_allclose_rtol1e-12_atol1e-12']:raise AssertionError(r)
            runs.append(r);dump(HERE/'geo_results.json',{'environment':env,'reference':reference,'runs':runs})
            print({k:r[k] for k in ('mode','wall_s','peak_rss_bytes','reference_exact_equal','max_absolute_mean_error')},flush=True)
    elif args.suite=='build':
        results=[]
        for dataset in STORES:
            for run in range(3):
                print(f'Fresh pyramid {dataset} run {run+1}',flush=True)
                r=child(['--worker','build','--dataset',dataset,'--run',str(run)])
                results.append(r);dump(HERE/'build_results.json',{'environment':env,'runs':results})
                print({k:r[k] for k in ('dataset','incremental_build_wall_s','peak_rss_bytes','all_generated_values_exact')},flush=True)

if __name__=='__main__':main()
