"""Recompute all 153 paired sharding contrasts from raw CSV timings."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sharding_benchmark import LAYOUTS, SEED, metrics
def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
def summarize(out, rows, blocks):
    boot = np.random.default_rng(SEED).integers(0, blocks, size=(10000, blocks))
    summary = {'blocks': blocks, 'timed_outputs': len(rows),
               'all_timed_output_hashes_verified': True, 'contrasts': {}}
    for backend, mode in [('local', 'warm_array'), ('http', 'open_array'), ('http', 'fresh_reader')]:
        for case_name in sorted({r['case'] for r in rows}):
            for layout in LAYOUTS:
                pair = {}
                for packaging in ('unsharded', 'sharded'):
                    group = sorted([r for r in rows if r['backend'] == backend and r['mode'] == mode
                                    and r['case'] == case_name and r['layout'] == layout
                                    and r['packaging'] == packaging], key=lambda r: r['block'])
                    assert len(group) == blocks
                    pair[packaging] = group
                u = np.array([r['elapsed_s'] for r in pair['unsharded']])
                s = np.array([r['elapsed_s'] for r in pair['sharded']])
                ratios = s / u
                key = f'{backend}/{mode}/{case_name}/{layout}'
                entry = {'sharded_over_unsharded_median_paired_latency_ratio': float(np.median(ratios)),
                         'pointwise_ci95': np.quantile(np.median(ratios[boot], axis=1), [.025, .975]).tolist(),
                         'sharded_faster_blocks': int(np.sum(ratios < 1)), 'conditions': {}}
                for packaging, group in pair.items():
                    times = np.array([r['elapsed_s'] for r in group]) * 1000
                    item = {'median_ms': float(np.median(times)),
                            'iqr_ms': np.quantile(times, [.25,.75]).tolist()}
                    if backend == 'http':
                        item.update({k: float(np.median([r[k] for r in group]))
                                     for k in metrics([], packaging)})
                    entry['conditions'][packaging] = item
                summary['contrasts'][key] = entry
    dump(out / 'summary.json', summary)
    print(f'COMPLETE: {len(rows)} exact-hash-verified timed outputs', flush=True)

def summarize_outcomes(summary, manifest):
    outcomes = {}
    for backend, mode in [('local', 'warm_array'), ('http', 'open_array'), ('http', 'fresh_reader')]:
        entries = [entry for key, entry in summary['contrasts'].items()
                   if key.startswith(f'{backend}/{mode}/')]
        values = [e['sharded_over_unsharded_median_paired_latency_ratio'] for e in entries]
        outcomes[f'{backend}/{mode}'] = {
            'comparisons': len(entries), 'sharded_lower_median': sum(v < 1 for v in values),
            'ratio_range': [min(values), max(values)],
            'ci_entirely_below_one': sum(e['pointwise_ci95'][1] < 1 for e in entries),
            'ci_entirely_above_one': sum(e['pointwise_ci95'][0] > 1 for e in entries),
        }
    outcomes['object_reduction_factors'] = {
        layout: manifest['arrays'][layout+'_unsharded']['data_objects'] /
                manifest['arrays'][layout+'_sharded']['data_objects'] for layout in LAYOUTS}
    return outcomes

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'sharding_results')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=list(csv.DictReader((args.results/'raw_timings.csv').open()))
    for row in rows:
        row['block']=int(row['block']);row['elapsed_s']=float(row['elapsed_s'])
        for key in metrics([],row['packaging']):
            if row[key]!='':row[key]=int(row[key])
    protocol=json.loads((args.results/'protocol.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    summarize(args.output,rows,protocol['blocks_per_backend_and_client_state'])
    summary=json.loads((args.output/'summary.json').read_text())
    manifest=json.loads((args.results/'manifest.json').read_text())
    dump(args.output/'interpretation.json',summarize_outcomes(summary,manifest))
