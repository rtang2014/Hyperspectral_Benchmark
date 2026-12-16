"""Verify all repeated-build summaries from the released 114 raw measurements."""
import csv,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'current_study'

def main():
    raw=json.loads((HERE/'repeat_builds_raw.json').read_text())
    summary=json.loads((HERE/'repeat_builds_summary.json').read_text())
    compact=json.loads((HERE/'repeat_builds_compact.json').read_text())
    assert len(raw)==114 and summary['builds']==114 and summary['candidate_pairs']==38
    for row in summary['summaries']:
        values=[r['build_s'] for r in raw if (r['dataset'],r['configuration'])==(row['dataset'],row['configuration'])]
        original=json.loads((SRC/'records'/f"{row['dataset']}_{row['configuration']}.json").read_text())['build_s']
        assert len(values)==3
        assert row['n']==3 and row['min_s']==min(values) and row['max_s']==max(values)
        assert row['median_s']==float(np.median(values)) and row['original_s']==original
        assert row['median_over_original']==float(np.median(values)/original)
    for row in compact:
        pairs=[r for r in summary['summaries'] if r['dataset']==row['dataset']]
        assert row['candidate_pairs']==len(pairs) and row['builds']==3*len(pairs)
        assert row['min_pair_median_s']==min(r['median_s'] for r in pairs)
        assert row['max_pair_median_s']==max(r['median_s'] for r in pairs)
        assert row['median_repeated_over_original']==float(np.median([r['median_over_original'] for r in pairs]))
        assert row['largest_within_pair_range_s']==max(r['max_s']-r['min_s'] for r in pairs)
    tab=list(csv.DictReader((HERE/'repeat_builds_raw.csv').open()))
    assert len(tab)==len(raw)
    for a,b in zip(tab,raw):
        for key,value in b.items():
            assert a[key]==str(value)
    print(json.dumps({'raw_builds':len(raw),'pairs':38,'repetitions_per_pair':3,'summary_matches_raw':True,'compact_matches_summary':True,'csv_matches_json':True},indent=2))

if __name__=='__main__':main()
