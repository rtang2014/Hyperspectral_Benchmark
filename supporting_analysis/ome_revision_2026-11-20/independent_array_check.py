"""Validate empirical selections using TensorStore without zarr-python imports.

Run separately after benchmarks, in an isolated environment with numpy and
tensorstore. This validates array decoding, not OME or spectral interpretation.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import tensorstore as ts

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,default=ROOT/'sharding_results')
parser.add_argument('--store-root',type=Path,help='Directory containing the six store directories; defaults to RESULTS/stores when recorded paths are absent')
args = parser.parse_args()
RESULTS = args.results
manifest = json.loads((RESULTS / 'manifest.json').read_text())
cases = json.loads((RESULTS / 'protocol.json').read_text())['cases']
checks = []
for name, item in manifest['arrays'].items():
    store = args.store_root / name if args.store_root else Path(item['path'])
    if not store.exists() and not args.store_root:
        store = RESULTS / 'stores' / name
    array = ts.open({'driver': 'zarr3', 'kvstore': {'driver': 'file',
                     'path': str(store.resolve()) + '/'},
                     'open': True}).result()
    assert list(array.shape) == manifest['shape']
    assert np.dtype(array.dtype.numpy_dtype) == np.dtype(manifest['dtype'])
    for case_name, case in cases.items():
        key = tuple(slice(*part) if isinstance(part, list) else part
                    for part in case['selection'])
        actual = np.asarray(array[key].read().result())
        sha = hashlib.sha256(memoryview(np.ascontiguousarray(actual)).cast('B')).hexdigest()
        assert sha == case['reference_sha256'], (name, case_name)
        checks.append({'configuration': name, 'case': case_name,
                       'output_shape': list(actual.shape), 'output_sha256': sha,
                       'canonical_reference_match': True})
    print(f'TensorStore validated {name}: {len(cases)} selections', flush=True)
assert len(checks) == 102
report = {'date_utc': datetime.now(timezone.utc).isoformat(),
          'python': sys.version, 'tensorstore': importlib.metadata.version('tensorstore'),
          'numpy': np.__version__, 'zarr_python_imported': 'zarr' in sys.modules,
          'scope': 'Array decoding of 102 selections; no domain-metadata interpretation or timing claim',
          'all_checks_passed': True, 'checks': checks}
(RESULTS / 'independent_array_check.json').write_text(json.dumps(report, indent=2))
print('Independent array check passed: 102 exact canonical hashes; zarr-python not imported')
