"""Reproduce read amplification, consolidation, and retained wavelength checks.
This module contains analysis only and has no Word/document dependencies.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import h5py
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def analyze():
    manifest = json.loads((CHUNKS / 'manifest.json').read_text())
    amplification = []
    for name, entry in manifest['selections'].items():
        logical = math.prod(len(range(*part)) if isinstance(part, list) else 1
                            for part in entry['selection']) * 8
        layouts = {}
        for layout, stats in entry['stats'].items():
            chunk_shape = manifest['arrays'][layout]['chunks']
            estimated = stats['intersecting_chunk_count'] * math.prod(chunk_shape) * 8
            assert estimated == stats['nominal_decoded_bytes']
            layouts[layout] = {
                'estimated_decoded_bytes': estimated,
                'estimated_decoded_amplification': estimated / logical,
                'intersected_compressed_payload_bytes': stats['payload_bytes'],
                'intersecting_chunks': stats['intersecting_chunk_count'],
            }
        amplification.append({'selection': name, 'logical_bytes': logical,
                              'layouts': layouts})

    stores = json.loads((AUDIT / 'supplementary_store_manifest.json').read_text())
    consolidation = []
    for store in stores['stores']:
        path = DATA / store['path_relative_to_data_root']
        root = json.loads((path / 'zarr.json').read_text()) if (path / 'zarr.json').exists() else {}
        item = {'path': store['path_relative_to_data_root'],
                'v2_zmetadata_present': (path / '.zmetadata').exists(),
                'v3_consolidated_metadata_present': root.get('consolidated_metadata') is not None}
        assert not item['v2_zmetadata_present'] and not item['v3_consolidated_metadata_present']
        consolidation.append(item)

    header = (DATA / 'Beef.hdr').read_text()
    vectors = {}
    for name in ['wavelength', 'fwhm']:
        match = re.search(r'(?i)\b' + name + r'\s*=\s*\{([^}]*)\}', header)
        vectors[name] = np.array([float(x) for x in match.group(1).split(',') if x.strip()])
    root = json.loads((DATA / 'Beef_fixed.ome.zarr/zarr.json').read_text())
    stored = np.array(root['attributes']['wavelength_nm'])
    with h5py.File(DATA / 'Beef.mat', 'r') as file:
        processed_wave = np.asarray(file['Wavelength']).reshape(-1)
    assert np.array_equal(stored, processed_wave)
    assert len(stored) == 510 == len(vectors['fwhm'])
    evidence = {
        'date': '2026-11-19',
        'scope': 'Metadata inspection and deterministic manifest analysis; no new timings or sharding experiment.',
        'amplification_method': 'Intersected nominal full chunks times float64 item size, including padded edge chunks; estimates, not decoder instrumentation.',
        'read_amplification': amplification,
        'consolidation': consolidation,
        'beef_wavelength': {
            'stored_location': 'Beef_fixed.ome.zarr/zarr.json attributes.wavelength_nm',
            'processed_source': 'Beef.mat Wavelength',
            'count': len(stored), 'matches_processed_vector_exactly': True,
            'maximum_difference_from_header_nm': float(np.max(np.abs(stored - vectors['wavelength']))),
            'source_fwhm_count': len(vectors['fwhm']),
            'source_fwhm_range': [float(vectors['fwhm'].min()), float(vectors['fwhm'].max())],
            'fwhm_in_original_pyramid_root': 'fwhm' in root['attributes'],
        },
        'inputs_sha256': {str(p): digest(p) for p in [
            CHUNKS / 'manifest.json', CHUNKS / 'environment.json',
            AUDIT / 'supplementary_store_manifest.json', AUDIT / 'source_checksums.json']},
    }
    (WORK / 'revision_evidence.json').write_text(json.dumps(evidence, indent=2))
    return evidence

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=Path(os.environ.get('OME_BENCH_DATA',BASE/'data')))
    parser.add_argument('--chunk-results',type=Path,default=BASE/'ome_revision_2026-10-17/chunk_results')
    parser.add_argument('--audit',type=Path,default=BASE/'ome_revision_2026-09-11/audit')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    DATA,CHUNKS,AUDIT,WORK=args.data_root,args.chunk_results,args.audit,args.output
    WORK.mkdir(parents=True,exist_ok=False)
    evidence=analyze()
    print(json.dumps({'selections':len(evidence['read_amplification']),
                      'stores':len(evidence['consolidation']),
                      'beef_wavelength':evidence['beef_wavelength']},indent=2))
