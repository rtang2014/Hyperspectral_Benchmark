"""Independent small numerical checks for build maps and NaN propagation."""
import json
import tempfile
from pathlib import Path
import warnings
import numpy as np
import zarr
from ome_zarr.scale import Scaler
import processing_benchmarks as p

def make_store(path, levels, chunks):
    root=zarr.open_group(path,mode='w',zarr_format=3)
    axes=[{'name':'c','type':'channel'},{'name':'y','type':'space'},{'name':'x','type':'space'}]
    datasets=[]
    for k,data in enumerate(levels):
        a=root.create_array(str(k),shape=data.shape,chunks=chunks,dtype=data.dtype,dimension_names=['c','y','x'])
        a[:]=data
        datasets.append({'path':str(k),'coordinateTransformations':[{'type':'scale','scale':[1,levels[0].shape[1]/data.shape[1],levels[0].shape[2]/data.shape[2]]}]})
    root.attrs['ome']={'version':'0.5','multiscales':[{'axes':axes,'datasets':datasets}]}

def main():
    report={}
    with tempfile.TemporaryDirectory() as temp:
        task=Path(temp);p.DATA=task/'data';p.HERE=task/'work';p.HERE.mkdir();p.DATA.mkdir()
        base=np.arange(3*33*47,dtype=np.float64).reshape(3,33,47)
        base[0,1,1]=np.nan
        levels=Scaler(method='nearest',max_layer=4).nearest(base)
        make_store(p.DATA/p.STORES['Beef'],levels,(2,5,7))
        built=p.build('Beef',0)
        report['odd_shape_build']={k:built[k] for k in ['all_generated_values_exact','validated_values']}
        tests=[]
        for kind in ['finite','nan','positive_infinity','mixed_infinities']:
            data=np.arange(3*7*11,dtype=np.float64).reshape(3,7,11)/7
            if kind=='nan':data[0,1,2]=np.nan
            elif kind=='positive_infinity':data[1,2,3]=np.inf
            elif kind=='mixed_infinities':data[2,1,2]=np.inf;data[2,4,8]=-np.inf
            make_store(p.DATA/p.STORES['Geo'],[data],(2,3,4))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                p.reduction('spatial')
                expected=np.mean(data,axis=(1,2),dtype=np.float64)
            actual=np.load(p.HERE/'geo_spatial_means.npy')
            passed=bool(np.allclose(actual,expected,rtol=1e-12,atol=1e-12,equal_nan=True))
            assert passed,kind
            tests.append({'case':kind,'direct_numpy_mean_match':passed})
        report['nan_and_infinity_policy_cases']=tests
    target=Path(__file__).with_name('numerical_checks.json')
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))

if __name__=='__main__':main()
