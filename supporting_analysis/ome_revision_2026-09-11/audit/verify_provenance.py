#!/usr/bin/env python3
"""Optional streaming file checksums and full Beef raw-to-derivative comparison.

This reads ~8 GB of local data; run separately from performance benchmarks.
It does not alter source data. A numerical match to a candidate transformation
does not establish who performed it, why, or the original software settings.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np


def file_sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-root','--data-dir',dest='data_root',type=Path,
                        default=os.environ.get('OME_BENCH_DATA'))
    parser.add_argument('--output',type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    if args.data_root is None:parser.error('Set --data-dir or OME_BENCH_DATA')
    b=args.data_root;out=args.output;out.mkdir(parents=True,exist_ok=True)
    checks={}
    for name in ['Beef.raw','Beef.hdr','Beef.mat','canola.npy','canola.hdr']:
        path=b/name; start=time.perf_counter()
        checks[name]={'sha256_file':file_sha256(path),'bytes':path.stat().st_size,'elapsed_s':time.perf_counter()-start,
                      'role':{'Beef.raw':'original local sensor raw candidate','Beef.hdr':'original local ENVI header',
                              'Beef.mat':'processed local MATLAB derivative used for canonical sources',
                              'canola.npy':'local NPY derivative used for conversion; public archive member unresolved',
                              'canola.hdr':'generated float64 BIP export header'}[name]}
    (out/'source_checksums.json').write_text(json.dumps(checks,indent=2)+'\n')
    raw=np.memmap(b/'Beef.raw',dtype='<u2',mode='r',shape=(1514,510,638))
    canonical=np.load(b/'Beef_canonical.npy',mmap_mode='r')
    mismatch=0; raw_zero_at_mismatch=0; candidate_bad=0; total=0; examples=[];start=time.perf_counter()
    for c0 in range(0,510,8):
        c1=min(c0+8,510); actual=np.asarray(canonical[c0:c1]); source=np.asarray(raw[:,c0:c1,:]).transpose(1,2,0)
        bad=actual!=source; count=int(np.count_nonzero(bad)); mismatch+=count;total+=actual.size
        raw_zero_at_mismatch+=int(np.count_nonzero(bad & (source==0)))
        if count and len(examples)<12:
            for p in np.argwhere(bad)[:12-len(examples)]:
                pos=tuple(map(int,p));examples.append({'c_y_x':[c0+pos[0],pos[1],pos[2]],'raw':int(source[pos]),'canonical':float(actual[pos])})
        candidate=source.astype(np.float64)
        for i,c in enumerate(range(c0,c1)):
            if 0<c<509:
                neighbors=(np.asarray(raw[:,c-1,:],dtype=np.float64).T+np.asarray(raw[:,c+1,:],dtype=np.float64).T)*0.5
                candidate[i]=np.where(source[i]==0,neighbors,candidate[i])
        candidate_bad+=int(np.count_nonzero(actual!=candidate))
    report={'comparison':'Beef_canonical.npy[c,y,x] versus Beef.raw BIL[x,c,y] cast to float64',
            'elements_compared':total,'mismatches':mismatch,'mismatch_percent':100*mismatch/total,
            'raw_zero_at_mismatch':raw_zero_at_mismatch,'full_array_equal':mismatch==0,
            'source_raw_shape_line_band_sample':[1514,510,638],'source_raw_dtype':'<u2',
            'canonical_shape_c_y_x':list(canonical.shape),'canonical_dtype':str(canonical.dtype),
            'candidate_transform':'Transpose raw BIL (lines,bands,samples) to (bands,samples,lines); cast float64; for interior channels only, replace a zero raw value with average of its two original neighboring-channel values at that pixel; endpoints unchanged.',
            'candidate_transform_mismatches':candidate_bad,'candidate_transform_exact_match':candidate_bad==0,
            'interpretation':'Empirical numerical comparison, not documentary evidence of historical processing. Benchmark y,x are ENVI samples,lines respectively.',
            'elapsed_s':time.perf_counter()-start,'mismatch_examples':examples}
    (out/'beef_raw_equivalence.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'checksums':checks,'beef_equivalence':report}))


if __name__=='__main__':main()
