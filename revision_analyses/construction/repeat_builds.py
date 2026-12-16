"""Rerun the revision-session build protocol with separately supplied exact inputs.

The frozen 114 measurements are never overwritten by the default output location.
New timings are machine- and session-dependent and are not expected to match them.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse,csv,hashlib,json,platform,random,resource,shutil,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np

PACKAGE=Path(__file__).resolve().parents[2]
SRC=PACKAGE/'current_study'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from selector_experiment import CONFIGS

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def worker(name,cid,input_dir,output_dir):
    import zarr,numcodecs
    from zarr.codecs import BloscCodec,BytesCodec
    c=next(c for c in CONFIGS if c['id']==cid)
    zarr.config.set({'async.concurrency':4,'threading.max_workers':4})
    numcodecs.blosc.set_nthreads(1)
    source=np.load(input_dir/f'{name}.npy',mmap_mode='r')
    temp=Path(tempfile.mkdtemp(prefix='selector_repeat_',dir=str(output_dir)))
    try:
        arrays={};start=time.perf_counter()
        for level in range(c['depth']+1):
            s=2**level;v=source[:,::s,::s]
            chunks=(min(c['chunks'][0],v.shape[0]),min(v.shape[1],max(8,c['chunks'][1]//s)),min(v.shape[2],max(8,c['chunks'][2]//s)))
            arrays[level]=zarr.create_array(str(temp/str(level)),data=np.asarray(v),chunks=chunks,zarr_format=3,dimension_names=('c','y','x'),serializer=BytesCodec(endian='little'),compressors=[BloscCodec(cname='zstd',clevel=5,shuffle='shuffle',typesize=8)])
        metadata={'ome':{'version':'0.5','multiscales':[{'axes':[{'name':'c','type':'channel'},{'name':'y','type':'space'},{'name':'x','type':'space'}],'datasets':[{'path':str(l),'coordinateTransformations':[{'type':'scale','scale':[1,2**l,2**l]}]}for l in arrays]}]}}
        (temp/'zarr.json').write_text(json.dumps({'zarr_format':3,'node_type':'group','attributes':metadata}))
        build=time.perf_counter()-start
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS ru_maxrss is bytes; Linux reports KiB. Original records are macOS.
        rss_bytes=rss if sys.platform=='darwin' else rss*1024
        checked=0
        for level,a in arrays.items():
            assert np.array_equal(a[:],source[:,::2**level,::2**level],equal_nan=True)
            checked+=a.size
        return {'dataset':name,'configuration':cid,'build_s':build,'rss_before_validation_bytes':rss_bytes,'checked_values':checked,'stored_bytes':sum(p.stat().st_size for p in temp.rglob('*') if p.is_file())}
    finally:
        shutil.rmtree(temp)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True,help='Directory of exact canonical Beef.npy, Canola.npy, Geo.npy, Beef_reshape.npy and IndianPine.npy inputs; see current_study/subset_manifest.json.')
    parser.add_argument('--output-dir',type=Path,default=HERE/'recomputed_builds',help='Fresh output directory; must not contain released measurements.')
    parser.add_argument('--run',action='store_true',help='Explicitly collect new build measurements after validating canonical inputs.')
    parser.add_argument('--worker',nargs=2,metavar=('DATASET','CONFIGURATION'),help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker,args.input_dir,args.output_dir)))
        return
    if not args.run:
        parser.error('No measurements taken. Supply --run and a fresh --output-dir to run the experiment.')
    if args.output_dir.resolve()==HERE.resolve():
        parser.error('Choose a separate output directory; the frozen evidence directory is protected.')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory must be absent or empty.')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((SRC/'subset_manifest.json').read_text())
    for entry in manifest:
        path=args.input_dir/(entry['dataset']+'.npy')
        if not path.is_file():parser.error('Missing canonical input '+path.name)
        if digest(path)!=entry['npy_file_sha256']:parser.error('Input checksum mismatch '+path.name)
        a=np.load(path,mmap_mode='r')
        assert list(a.shape)==entry['shape'] and a.dtype==np.dtype('float64')
    saved=json.loads((SRC/'selector_results.json').read_text())
    pairs=set()
    for d in saved['decisions']:
        if d['status']=='selected':
            pairs.update((d['dataset'],cid) for cid in [d['recommended'],d['best_tested_feasible'],'c4_d4'])
    for m in manifest:pairs.add((m['dataset'],'c8_d0'))
    assert len(pairs)==38
    jobs=[(name,cid,rep) for name,cid in sorted(pairs) for rep in range(3)]
    random.Random(20261124).shuffle(jobs)
    rows=[];start=time.perf_counter()
    for j,(name,cid,rep) in enumerate(jobs):
        p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--input-dir',str(args.input_dir.resolve()),'--output-dir',str(args.output_dir.resolve()),'--worker',name,cid],capture_output=True,text=True,check=True)
        row=json.loads(p.stdout);row['repetition']=rep;rows.append(row)
        if (j+1)%15==0:print(f'{j+1}/{len(jobs)} builds completed',flush=True)
    (args.output_dir/'repeat_builds_raw.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (args.output_dir/'repeat_builds_raw.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summaries=[]
    for name,cid in sorted(pairs):
        values=[x['build_s'] for x in rows if x['dataset']==name and x['configuration']==cid]
        original=json.loads((SRC/'records'/f'{name}_{cid}.json').read_text())['build_s']
        summaries.append({'dataset':name,'configuration':cid,'n':len(values),'median_s':float(np.median(values)),'min_s':min(values),'max_s':max(values),'original_s':original,'median_over_original':float(np.median(values)/original)})
    result={'scope':'Post hoc independent-session sensitivity, 3 fresh processes per input/candidate; original timings/models frozen','wall_s':time.perf_counter()-start,'python':sys.version,'platform':platform.platform(),'candidate_pairs':len(pairs),'builds':len(rows),'summaries':summaries}
    (args.output_dir/'repeat_builds_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='summaries'},indent=2))

if __name__=='__main__':main()
