"""Read-only tests: genuine Linux records plus explicitly synthetic in-memory cases.
No synthetic record is written to a benchmark result or used for reporting.
"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'supplied_linux/PCA_Benchmark_Evidence'
REPORT = ROOT / 'mac_code/summarize_pca.py'
spec = importlib.util.spec_from_file_location('mac_pca_report', REPORT)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
checks = []

def succeeds(name, fn):
    fn(); checks.append({'test': name, 'pass': True})

def rejects(name, fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), (name, str(error))
        checks.append({'test': name, 'pass': True, 'expected_error': str(error)})
    else:
        raise AssertionError(f'{name}: accepted invalid synthetic records')

source_files = [EVIDENCE/'summarize_pca.py', EVIDENCE/'benchmark_pca.py']
source_files += [p for p in (EVIDENCE/'results').rglob('*') if p.is_file()]
before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
runs = [report.read_run(EVIDENCE/'results'/name)[0] for name in ('IndianPine64','IndianPine220')]
succeeds('original Linux runs load and validate', lambda: report.validate_reporting_scope(runs))
assert report.validate_reporting_scope(runs)['platform_family'] == 'Linux'
linux_text = report.findings_text(runs)
assert 'Linux /proc/self/status VmHWM' in linux_text
assert 'native KiB' in linux_text
checks.append({'test': 'Linux narrative uses recorded memory method', 'pass': True})

mac = copy.deepcopy(runs)
for run in mac:
    run['environment']['platform'] = 'macOS-26.7.3-arm64-arm-64bit'
    run['environment']['machine'] = 'arm64'
    for row in run['conditions']:
        row['absolute_peak_rss_mib']['methods'] = [report.SUPPORTED_MEMORY_METHODS['Darwin']]
scope = report.validate_reporting_scope(mac)
assert scope['platform_family'] == 'Darwin'
assert scope['confidence_interval_scope'].startswith('Technical repeats within one macOS (Darwin)')
text = report.findings_text(mac)
assert 'separate macOS (Darwin) session' in text
assert 'Darwin resource.ru_maxrss' in text and 'native bytes' in text
assert 'Linux /proc' not in text and 'Linux session' not in text
checks.append({'test': 'synthetic macOS metadata accepted with truthful narrative', 'pass': True})

darwin = copy.deepcopy(mac)
for run in darwin: run['environment']['platform'] = 'Darwin-25.7.0-arm64-arm-64bit'
succeeds('Darwin platform spelling accepted', lambda: report.validate_reporting_scope(darwin))

for name, template, modifier, message in [
    ('reject Darwin records with Linux method', mac, lambda r: r[0]['conditions'][0]['absolute_peak_rss_mib'].update(methods=[report.SUPPORTED_MEMORY_METHODS['Linux']]), 'Expected Darwin memory method'),
    ('reject Linux records with Darwin method', runs, lambda r: r[0]['conditions'][0]['absolute_peak_rss_mib'].update(methods=[report.SUPPORTED_MEMORY_METHODS['Darwin']]), 'Expected Linux memory method'),
    ('reject missing memory method', mac, lambda r: r[0]['conditions'][0]['absolute_peak_rss_mib'].update(methods=[]), 'Expected Darwin memory method'),
    ('reject mixed memory methods', mac, lambda r: r[0]['conditions'][0]['absolute_peak_rss_mib'].update(methods=list(report.SUPPORTED_MEMORY_METHODS.values())), 'Expected Darwin memory method'),
    ('reject unsupported Windows platform', runs, lambda r: r[0]['environment'].update(platform='Windows-11'), 'Unsupported recorded'),
    ('reject mixed-platform selections', mac, lambda r: r[0]['environment'].update(platform='Linux-6.18-x86_64'), 'different execution platforms'),
    ('reject mixed same-family environments', mac, lambda r: r[0]['environment'].update(platform='macOS-27.0-arm64-arm-64bit'), 'different recorded execution environments'),
    ('reject incomplete 19-block run', mac, lambda r: r[0].update(timing_blocks=19), '20 timing blocks'),
    ('reject only two memory workers', mac, lambda r: r[0].update(memory_repeats=2), 'three memory workers'),
]:
    mutated = copy.deepcopy(template); modifier(mutated)
    rejects(name, lambda: report.validate_reporting_scope(mutated), message)

# Check read_run rejects data-design corruption before generating any output.
directory = EVIDENCE/'results'/'IndianPine64'
raw = report.load_csv(directory/'rawtimings.csv')
mem = report.load_csv(directory/'memory.csv')
summ = report.load_csv(directory/'summary.csv')
original_csv = report.load_csv

def read_with_rows(raw_rows=raw, mem_rows=mem):
    def csv_rows(path):
        if path.name == 'rawtimings.csv': return copy.deepcopy(raw_rows)
        if path.name == 'memory.csv': return copy.deepcopy(mem_rows)
        return original_csv(path)
    with patch.object(report, 'load_csv', side_effect=csv_rows):
        return report.read_run(directory)

bad = copy.deepcopy(raw); bad.append(copy.deepcopy(raw[0]))
rejects('reject extra timing row', lambda: read_with_rows(raw_rows=bad), 'Incomplete or unexpected')
bad = copy.deepcopy(raw); bad[0]['condition'] = 'unknown_condition'
rejects('reject unknown timing condition', lambda: read_with_rows(raw_rows=bad), 'Incomplete or unexpected')
bad = copy.deepcopy(mem)
cond = bad[0]['condition']; ids = [i for i, row in enumerate(bad) if row['condition'] == cond]
bad[ids[1]]['repeat'] = bad[ids[0]]['repeat']
rejects('reject duplicate memory repeat IDs', lambda: read_with_rows(mem_rows=bad), 'Incomplete or duplicated')
bad = copy.deepcopy(raw)
cond = bad[0]['condition']; ids = [i for i, row in enumerate(bad) if row['condition'] == cond]
bad[ids[1]]['block'] = bad[ids[0]]['block']
rejects('reject duplicate paired timing blocks', lambda: read_with_rows(raw_rows=bad), 'Unpaired timing blocks')

after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
assert before == after
checks.append({'test': f'{len(before)} original evidence files retain exact SHA-256', 'pass': True})
(ROOT/'mac_code/report_guard_validation.json').write_text(json.dumps({'tests': checks, 'all_pass': True, 'tests_count': len(checks), 'synthetic_metadata_scope': 'In-memory guard tests only; no synthetic measurements saved or reported', 'benchmark_measurements_executed': False}, indent=2)+'\n')
print(f'{len(checks)} guard tests passed; originals unchanged')
