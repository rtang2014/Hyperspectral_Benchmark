#!/usr/bin/env python3
"""Independent, standard-library NGFF multiscale metadata implementation.

Supports the local single-image NGFF 0.4/0.5 subset used in this study.
This is not a general NGFF validator or a cross-product interoperability test.
It imports neither zarr nor ome_zarr. Fixture payloads are little-endian uint16
with one uncompressed chunk per level. Discovery never assumes numeric paths.
"""
import argparse
import copy
import hashlib
import json
import math
import struct
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def transform_check(transforms, ndim):
    if not isinstance(transforms, list) or not transforms:
        raise ValueError('coordinateTransformations must be a nonempty list')
    kinds = [t.get('type') for t in transforms]
    if kinds not in (['scale'], ['scale','translation']):
        raise ValueError('Require one scale then optional translation')
    for t in transforms:
        values = t.get(t['type'])
        if not isinstance(values, list) or len(values) != ndim or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):
            raise ValueError('Transform vector dimensionality/values invalid')
        if t['type'] == 'scale' and any(v <= 0 for v in values):
            raise ValueError('Scale values must be positive')


def discover(root):
    root = Path(root)
    if (root/'zarr.json').exists():
        top = read_json(root/'zarr.json'); ome = top.get('attributes',{}).get('ome',{})
        if top.get('zarr_format') != 3 or top.get('node_type') != 'group' or ome.get('version') != '0.5':
            raise ValueError('Expected NGFF 0.5 Zarr v3 group')
        version = '0.5'
    else:
        ome = read_json(root/'.zattrs'); version = '0.4'
    images = ome.get('multiscales')
    if not isinstance(images,list) or len(images)!=1:
        raise ValueError('This reader requires one declared multiscale image')
    ms=images[0]
    if version=='0.4' and ms.get('version')!='0.4':
        raise ValueError('Expected NGFF 0.4 multiscale metadata')
    axes=ms.get('axes',[]); names=[a.get('name') for a in axes]
    if not 2<=len(axes)<=5 or any(not isinstance(x,str) or not x for x in names) or len(set(names))!=len(names):
        raise ValueError('Invalid axes names or dimensionality')
    types=[a.get('type') for a in axes]
    if types.count('space') not in [2,3] or types.count('channel')>1 or types.count('time')>1:
        raise ValueError('Invalid axis types')
    rank={'time':0,'channel':1,'space':2}
    if [rank.get(v,1) for v in types] != sorted(rank.get(v,1) for v in types):
        raise ValueError('Invalid axis order')
    global_t=ms.get('coordinateTransformations',[])
    if global_t: transform_check(global_t,len(axes))
    levels=[]; seen=set(); previous=None
    for d in ms.get('datasets',[]):
        rel=d.get('path')
        if not isinstance(rel,str) or not rel or Path(rel).is_absolute() or '..' in Path(rel).parts or rel in seen:
            raise ValueError('Invalid/duplicate dataset path')
        seen.add(rel)
        a=read_json(root/rel/('zarr.json' if version=='0.5' else '.zarray'))
        shape=a.get('shape',[])
        if len(shape)!=len(axes) or any(not isinstance(v,int) or v<=0 for v in shape):
            raise ValueError('Array dimensions do not match declared axes')
        if version=='0.5' and a.get('dimension_names') != names:
            raise ValueError('NGFF 0.5 dimension_names must exactly match axes')
        transform_check(d.get('coordinateTransformations'),len(axes))
        if previous and any(n>old for n,old in zip(shape,previous)):
            raise ValueError('datasets must be ordered from highest to lowest resolution')
        previous=shape
        levels.append({'path':rel,'shape':shape,'dimension_names':a.get('dimension_names'),
                       'coordinateTransformations':d['coordinateTransformations']})
    if not levels: raise ValueError('No declared levels')
    return {'ngff_version':version,'axes':axes,'levels':levels,'group_coordinateTransformations':global_t}


def map_coordinate(discovered, level_index, coordinates):
    result=list(coordinates)
    for t in discovered['levels'][level_index]['coordinateTransformations']+discovered['group_coordinateTransformations']:
        result=[a*b for a,b in zip(result,t['scale'])] if t['type']=='scale' else [a+b for a,b in zip(result,t['translation'])]
    return result


def create_fixture(root):
    root.mkdir(parents=True,exist_ok=True)
    axes=[{'name':'c','type':'channel'},{'name':'y','type':'space','unit':'micrometer'},{'name':'x','type':'space','unit':'micrometer'}]
    # Lexicographic order is deliberately unrelated to resolution order.
    specs=[('z_native',[3,8,12],[1,0.5,0.25]),('a_medium',[3,4,6],[1,1,0.5]),('m_overview',[3,2,3],[1,2,1])]
    datasets=[]
    for level,(name,shape,scale) in enumerate(specs):
        d=root/name; (d/'c'/'0'/'0').mkdir(parents=True,exist_ok=True)
        array={'zarr_format':3,'node_type':'array','shape':shape,'data_type':'uint16',
               'chunk_grid':{'name':'regular','configuration':{'chunk_shape':shape}},
               'chunk_key_encoding':{'name':'default','configuration':{'separator':'/'}},
               'fill_value':0,'codecs':[{'name':'bytes','configuration':{'endian':'little'}}],
               'dimension_names':['c','y','x'],'attributes':{}}
        (d/'zarr.json').write_text(json.dumps(array,indent=2)+'\n')
        values=[1000*c+100*(y*(2**level))+x*(2**level) for c in range(shape[0]) for y in range(shape[1]) for x in range(shape[2])]
        (d/'c'/'0'/'0'/'0').write_bytes(struct.pack('<'+'H'*len(values),*values))
        datasets.append({'path':name,'coordinateTransformations':[{'type':'scale','scale':scale},{'type':'translation','translation':[0,10,20]}]})
    top={'zarr_format':3,'node_type':'group','attributes':{'ome':{'version':'0.5','multiscales':[{'name':'releasable synthetic hyperspectral fixture','axes':axes,'datasets':datasets}]}}}
    (root/'zarr.json').write_text(json.dumps(top,indent=2)+'\n')
    return top


def run_demo(output):
    root=output/'nonnumeric_levels.ome.zarr'; top=create_fixture(root); discovered=discover(root)
    assert [a['name'] for a in discovered['axes']]==['c','y','x']
    assert [d['path'] for d in discovered['levels']] != sorted(d['path'] for d in discovered['levels'])
    pixel_tests=[]
    for index,d in enumerate(discovered['levels']):
        raw=(root/d['path']/'c'/'0'/'0'/'0').read_bytes(); shape=d['shape']
        values=struct.unpack('<'+'H'*(len(raw)//2),raw)
        location=(2,1,1); offset=(location[0]*shape[1]+location[1])*shape[2]+location[2]
        actual=values[offset]; expected=2000+101*(2**index)
        assert actual==expected
        mapped=map_coordinate(discovered,index,location)
        expected_mapped=[2,10+0.5*(2**index),20+0.25*(2**index)]
        assert mapped==expected_mapped
        pixel_tests.append({'level_path':d['path'],'selection_c_y_x':location,'actual':actual,'expected':expected,
                            'mapped_coordinate':mapped,'expected_mapped_coordinate':expected_mapped,
                            'payload_sha256':hashlib.sha256(raw).hexdigest()})
    failures=[]
    def expect_failure(name, file, bad, restore):
        file.write_text(json.dumps(bad))
        try:
            discover(root)
        except ValueError as e:
            failures.append({'case':name,'rejected':True,'reason':str(e)})
        else:
            raise AssertionError(name+' was accepted')
        finally:
            file.write_text(json.dumps(restore,indent=2)+'\n')
    f=root/'a_medium'/'zarr.json'; a=read_json(f)
    bad=copy.deepcopy(a); bad.pop('dimension_names');expect_failure('missing_dimension_names',f,bad,a)
    bad=copy.deepcopy(a); bad['dimension_names']=['c','x','y'];expect_failure('mismatched_dimension_names',f,bad,a)
    bad=copy.deepcopy(top);bad['attributes']['ome']['multiscales'][0]['datasets'][1]['coordinateTransformations'][0]['scale']=[1,2];expect_failure('wrong_transform_length',root/'zarr.json',bad,top)
    bad=copy.deepcopy(top);bad['attributes']['ome']['multiscales'][0]['datasets'].reverse();expect_failure('reversed_resolution_order',root/'zarr.json',bad,top)
    bad=copy.deepcopy(top);bad['attributes']['ome']['multiscales'][0]['axes'][1]['name']='c';expect_failure('duplicate_axis_names',root/'zarr.json',bad,top)
    result={'scope':'Independent standard-library implementation of local single-image NGFF metadata; no ome_zarr/Zarr reader internals. Synthetic fixture, not a cross-product interoperability test or full NGFF conformance certification.',
            'discovered':discovered,'lexicographic_path_order':sorted(d['path'] for d in discovered['levels']),
            'path_order_from_metadata':[d['path'] for d in discovered['levels']], 'pixel_tests':pixel_tests,
            'negative_cases':failures,'all_assertions_passed':True}
    (output/'independent_reader_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'levels':len(pixel_tests),'negative_cases_rejected':len(failures),'all_assertions_passed':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).parent);p.add_argument('--discover',type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.discover: print(json.dumps(discover(args.discover),indent=2))
    else: run_demo(args.output)
