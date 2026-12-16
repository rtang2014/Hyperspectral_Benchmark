"""Add an institutionally identified external holdout without changing calibration."""
import hashlib,json,random,subprocess,sys
from pathlib import Path
import numpy as np
import tifffile
from selector_experiment import ROOT,CONFIGS,dump
source=ROOT/'19920612_AVIRIS_IndianPine_Site3.tif'
a=tifffile.imread(source);assert a.shape==(220,145,145) and a.dtype==np.uint16
v=a[:64].astype(np.float64);assert np.array_equal(v.astype(np.uint16),a[:64])
np.save(ROOT/'inputs/IndianPine.npy',v)
dump(ROOT/'independent_scene_protocol.json',{'source_file':source.name,'source_url':'https://purr.purdue.edu/publications/1947/serve/1/20540?el=3&download=1','doi':'10.4231/R7RX991C','version':'1','license':'CC0 1.0 Universal, repository record','acquisition':'June 12 1992, AVIRIS Indian Pine Test Site 3, Purdue Agronomy farm area','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_shape':list(a.shape),'source_dtype':str(a.dtype),'preprocessing':'Take original channels 0:64, retain all 145x145 pixels, promote uint16 to float64 exactly; no normalization or spatial interpolation','benchmark_sha256':hashlib.sha256(v.tobytes()).hexdigest(),'shape':list(v.shape),'calibration_use':False,'selection_fields':'Same requests as pilot; Python slice clipping at image edges; recorded output hashes required','candidates':'All 27 unchanged configurations; recommendation evaluated on the 21 previously declared held-out configurations','timing_blocks':20})
order=CONFIGS.copy();random.Random(20261124).shuffle(order)
for n,c in enumerate(order):
    subprocess.run([sys.executable,str(ROOT/'selector_experiment.py'),'--worker',c['id'],'--dataset','IndianPine','--blocks','20'],check=True)
    print(f'Independent scene {n+1}/27 {c["id"]}',flush=True)
