#!/usr/bin/env python3
"""Metadata-only audit of the archived 2026-08-11 benchmark.

Uses the standard library only. Never reads chunk payloads or modifies sources.
Run: python audit_metadata.py --data-root /path/to/archived/tests --output /path/to/audit
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text())


def metadata(path):
    if (path / 'zarr.json').exists():
        return read_json(path / 'zarr.json')
    if (path / '.zarray').exists():
        result = read_json(path / '.zarray')
        result['attributes'] = read_json(path / '.zattrs') if (path / '.zattrs').exists() else {}
        return result
    result = read_json(path / '.zgroup')
    result['attributes'] = read_json(path / '.zattrs') if (path / '.zattrs').exists() else {}
    return result


def audit_store(path, dataset, role, timed, source_base):
    root = metadata(path)
    attrs = root.get('attributes', {})
    ome = attrs.get('ome', attrs)
    multiscales = ome.get('multiscales', [])
    ms = multiscales[0] if multiscales else None
    axes = ms.get('axes') if ms else None
    if ms:
        paths = [d['path'] for d in ms['datasets']]
        transformations = {d['path']: d.get('coordinateTransformations') for d in ms['datasets']}
    elif 'shape' in root:
        paths, transformations = ['.'], {}
    else:
        paths = sorted(p.name for p in path.iterdir() if p.is_dir() and ((p/'zarr.json').exists() or (p/'.zarray').exists()))
        transformations = {}
    levels = []
    for index, rel in enumerate(paths):
        a = metadata(path / rel)
        if a.get('node_type') == 'group':
            continue
        names = a.get('dimension_names')
        levels.append({
            'manifest_index': index, 'path': rel, 'shape': a['shape'],
            'chunks': a.get('chunks', a.get('chunk_grid', {}).get('configuration', {}).get('chunk_shape')),
            'dtype': a.get('data_type', a.get('dtype')),
            'codecs': a.get('codecs'), 'compressor': a.get('compressor'), 'filters': a.get('filters'),
            'dimension_names': names,
            'coordinateTransformations': transformations.get(rel),
            'ngff_0_5_dimension_names_match_axes': (names == [v['name'] for v in axes]) if axes and ome.get('version') == '0.5' else None,
            'raw_array_metadata': a,
        })
    return {'dataset': dataset, 'role': role, 'path_relative_to_data_root': str(path.relative_to(source_base)),
            'timed_in_original_main_benchmark': bool(timed), 'timed_operations': timed,
            'zarr_format': root.get('zarr_format'), 'ngff_version': ome.get('version', ms.get('version') if ms else None),
            'axes': axes, 'group_coordinateTransformations': ms.get('coordinateTransformations') if ms else None,
            'levels': levels, 'raw_root_metadata': root,
            'level_order_note': 'NGFF datasets order' if ms else 'Listed paths are archival identifiers; generic Zarr does not define resolution semantics.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', '--data-dir', dest='data_root', type=Path,
                   default=os.environ.get('OME_BENCH_DATA'),
                   help='Archived benchmark tests folder (or OME_BENCH_DATA).')
    p.add_argument('--output', type=Path, default=Path(__file__).parent)
    args = p.parse_args()
    if args.data_root is None:
        p.error('Set --data-dir or OME_BENCH_DATA')
    b = args.data_root.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    old = read_json(b / 'ome_advantage_store_manifest.json')
    protocol = read_json(b / 'ome_advantage_protocol.json')
    stores = []
    relocate = lambda s: b / str(s).split('/tests/')[-1]
    for item in old['matched_v3_controls']:
        name = item['dataset']
        stores.append(audit_store(relocate(item['ome_pyramid']), name, 'original OME pyramid',
                                 ['direct-known-array metadata on level 0', 'generic pyramid metadata', 'OME reader metadata discovery',
                                  'stored level 4 overview', 'stored level 2 viewport', 'level 0 on-demand overview/viewport'] +
                                 (['Geo slab mean'] if name == 'Geo' else []), b))
        for c in item['controls']:
            timed = ['generic pyramid metadata'] if c['scale_scope'] == 'pyramid' and c['semantic_layer'] == 'plain Zarr' else []
            stores.append(audit_store(relocate(c['path']), name, c['scale_scope'] + ' / ' + c['semantic_layer'], timed, b))
    for item in old['beef_ome_wrappers']:
        stores.append(audit_store(relocate(item['plain_zarr_source']), 'Beef', 'plain source / ' + item['label'], [], b))
        stores.append(audit_store(relocate(item['ome_ngff_wrapper']), 'Beef', 'NGFF wrapper / ' + item['label'],
                                 ['channel 0 full plane', 'centered 128x128 all-channel crop'], b))
    counts = Counter()
    with (b / 'ome_advantage_raw_timings.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            counts[(row['experiment'], row['dataset'], row['task'], row['condition'])] += 1
    selections = []
    for name, v in protocol['multiscale'].items():
        original = next(s for s in stores if s['dataset'] == name and s['role'] == 'original OME pyramid')
        h, w = original['levels'][0]['shape'][1:]
        h4, w4 = original['levels'][4]['shape'][1:]
        selections.extend([
            {'dataset': name, 'task': 'overview', 'condition': 'level0-on-demand', 'level': 0, 'c': 0,
             'y': [0,h,1], 'x': [0,w,1], 'resampling': 'Four successive Scaler.nearest half-size operations, each flooring output dimensions.'},
            {'dataset': name, 'task': 'overview', 'condition': 'stored-level4', 'level': 4, 'c': 0, 'y': [0,h4,1], 'x': [0,w4,1]},
            {'dataset': name, 'task': 'viewport', 'condition': 'level0-on-demand', 'level': 0, 'c': 0,
             'y': v['viewport_level0_slices']['y']+[1], 'x': v['viewport_level0_slices']['x']+[1],
             'resampling': 'Two successive half-size operations on this 256x256 crop. Historic equality only verified for this specific selection.'},
            {'dataset': name, 'task': 'viewport', 'condition': 'stored-level2', 'level': 2, 'c': 0,
             'y': v['viewport_level2_slices']['y']+[1], 'x': v['viewport_level2_slices']['x']+[1]},
        ])
    selections.extend([
        {'dataset':'Beef','task':'single-band','conditions':'three NGFF 0.4 chunk wrappers','level':0,'c':0,'y':[0,638,1],'x':[0,1514,1]},
        {'dataset':'Beef','task':'all-band-crop','conditions':'three NGFF 0.4 chunk wrappers','level':0,'c':[0,510,1],'y':[255,383,1],'x':[693,821,1]},
        {'dataset':'Geo','task':'slab mean','level':0,'c_slabs':[[c,min(c+6,178),1] for c in range(0,178,6)],'y':[0,1024,1],'x':[0,30618,1]}
    ])
    result = {'schema_version':'1.0','audit_date':'2026-09-11','source_data_root':str(b),
              'index_convention':'zero-based Python slices [start, stop-exclusive, step]; integer channel indices remove channel dimension',
              'scope':'Metadata and archival raw timings; no new timing or pixel hashing in this script.',
              'critical_control_note':'Constructed single-scale controls and the plain source chunk arrays were not timed in the August main benchmark. The direct-known-array metadata condition opened original OME level 0. Plain pyramid controls were timed for generic metadata only; stored view I/O used original OME pyramids.',
              'stores':stores, 'historical_exact_selections':selections,
              'observed_timing_rows':[dict(zip(['experiment','dataset','task','condition'],k),rows=v) for k,v in sorted(counts.items())]}
    (args.output/'supplementary_store_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    levels = [v for s in stores for v in s['levels'] if v['ngff_0_5_dimension_names_match_axes'] is not None]
    summary = {'stores':len(stores),'all_arrays':sum(len(s['levels']) for s in stores),'ngff_0_5_levels_audited':len(levels),
               'dimension_names_match_axes':sum(v['ngff_0_5_dimension_names_match_axes'] for v in levels),
               'dimension_names_failures':[{'path':s['path_relative_to_data_root']+'/'+v['path'],'dimension_names':v['dimension_names']} for s in stores for v in s['levels'] if v['ngff_0_5_dimension_names_match_axes'] is False]}
    (args.output/'metadata_audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
