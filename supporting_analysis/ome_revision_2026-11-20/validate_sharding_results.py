"""Validate recorded timing hashes, range traces and paired summaries, without pixels."""
import argparse
import csv
import hashlib
import gzip
import json
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def validate(results):
    RESULTS=Path(results)
    raw = list(csv.DictReader((RESULTS / 'raw_timings.csv').open()))
    assert len(raw) == 9180
    manifest = json.loads((RESULTS / 'manifest.json').read_text())
    summary = json.loads((RESULTS / 'summary.json').read_text())
    protocol = json.loads((RESULTS / 'protocol.json').read_text())
    assert len(summary['contrasts']) == 153
    assert protocol['script_sha256'] == checksum(ROOT / 'sharding_benchmark.py')
    for row in raw:
        assert row['output_sha256'] == protocol['cases'][row['case']]['reference_sha256']
    by_operation = {f"{r['block']}:{r['order']}:{r['case']}:{r['configuration']}:{r['mode']}": r for r in raw if r['backend'] == 'http'}
    response_count = ranges = full_objects = 0
    trace_calls = 0
    trace_path=RESULTS/'http_request_traces.jsonl'
    if not trace_path.exists():
        trace_path=RESULTS/'http_request_traces.jsonl.gz'
    for line in (gzip.open(trace_path,'rt') if trace_path.suffix=='.gz' else trace_path.open()):
        call = json.loads(line)
        row = by_operation[call['operation']]
        records = call['responses']
        assert len(records) == int(row['requests'])
        assert sum((r['body_bytes'] for r in records)) == int(row['body_bytes'])
        for r in records:
            response_count += 1
            assert r['operation'] == call['operation']
            assert r['status'] in (200, 206) and (not r.get('connection_error'))
            size = r['object_bytes']
            request = r['request_range']
            if request is not None:
                assert request.startswith('bytes=') and ',' not in request
                spec = request[6:]
                left, right = spec.split('-', 1)
                if left:
                    expected_start = int(left)
                    expected_stop = min(size, int(right) + 1) if right else size
                else:
                    expected_start = max(0, size - int(right))
                    expected_stop = size
                assert r['status'] == 206
                assert (r['start'], r['stop']) == (expected_start, expected_stop)
                assert r['content_range'] == f'bytes {expected_start}-{expected_stop - 1}/{size}'
                assert r['body_bytes'] == (0 if r['method'] == 'HEAD' else expected_stop - expected_start)
                ranges += 1
            else:
                assert r['status'] == 200 and r['content_range'] is None
                assert r['body_bytes'] == (0 if r['method'] == 'HEAD' else size)
                full_objects += 1
        trace_calls += 1
    assert trace_calls == 6120
    for layout in ('full_spectrum', 'balanced', 'shallow_spectrum'):
        u = manifest['arrays'][layout + '_unsharded']
        s = manifest['arrays'][layout + '_sharded']
        assert s['data_bytes'] - u['data_bytes'] == s['data_objects'] * 68
        assert u['full_array_equality_verified_values'] == s['full_array_equality_verified_values'] == 492625320
    independent = json.loads((RESULTS / 'independent_array_check.json').read_text())
    assert independent['all_checks_passed'] and len(independent['checks']) == 102
    assert not independent['zarr_python_imported']
    audit = {'timed_outputs': len(raw), 'http_operations': trace_calls, 'recorded_responses': response_count, 'range_206_responses': ranges, 'whole_object_200_responses': full_objects, 'range_request_response_checks_passed': True, 'all_raw_output_hashes_match': True, 'paired_inner_payload_size_identity': True, 'independent_reader_checks': 102, 'synthetic_packaging_and_range_fixture_passed': 'Recorded separately; run sharding_benchmark.py --self-test to repeat'}
    groups={}
    for row in raw:
        key=(row['backend'],row['mode'],row['case'],row['layout'],row['packaging'])
        group=groups.setdefault(key,{})
        assert int(row['block']) not in group
        group[int(row['block'])]=float(row['elapsed_s'])
    assert len(groups)==306 and all(set(g)==set(range(30)) for g in groups.values())
    boot=np.random.default_rng(protocol['seed']).integers(0,30,size=(10000,30))
    for key,entry in summary['contrasts'].items():
        backend,mode,case,layout=key.split('/',2)[0],key.split('/')[1],None,None
        remainder=key[len(backend)+len(mode)+2:]
        case,layout=remainder.rsplit('/',1)
        u=groups[(backend,mode,case,layout,'unsharded')]
        s=groups[(backend,mode,case,layout,'sharded')]
        ratios=np.array([s[b]/u[b] for b in range(30)])
        assert abs(float(np.median(ratios))-entry['sharded_over_unsharded_median_paired_latency_ratio'])<1e-12
        ci=np.quantile(np.median(ratios[boot],axis=1),[.025,.975])
        assert np.allclose(ci,entry['pointwise_ci95'],rtol=0,atol=1e-12)
    print(json.dumps(audit,indent=2))
    return audit
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'sharding_results')
    validate(parser.parse_args().results)
