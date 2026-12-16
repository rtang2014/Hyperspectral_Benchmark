"""Paired hyperspectral sharding experiment; original data are read-only.

Run --self-test first, then --run. Each run gets a new output directory.
Shards package the exact compressed bytes of their unsharded counterpart.
This isolates packaging without a second compression pass or codec drift.
"""
from __future__ import annotations

import os
for _setting in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_setting] = '1'

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import itertools
import json
import math
from pathlib import Path
import platform
import random
import re
import socket
import struct
import sys
import tempfile
import threading
from time import perf_counter
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

import fsspec
import google_crc32c
import numcodecs
import numpy as np
import psutil
import zarr
from zarr.codecs import BloscCodec, BytesCodec
from zarr.storage import FsspecStore

zarr.config.set({'async.concurrency': 4, 'threading.max_workers': 4})
numcodecs.blosc.set_nthreads(1)

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'ome-zarr-py-0.13.0/tests'
HISTORICAL = ROOT.parent / 'ome_revision_2026-10-17/chunk_results/manifest.json'
SEED = 20261120
LAYOUTS = {'full_spectrum': (510, 64, 64), 'balanced': (128, 128, 256),
           'shallow_spectrum': (64, 256, 256)}
SHARD_MULTIPLES = (1, 2, 2)
INDEX_BYTES = math.prod(SHARD_MULTIPLES) * 16 + 4


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def slices(origin, shape, chunks):
    return tuple(slice(start, min(start + chunk, size))
                 for start, size, chunk in zip(origin, shape, chunks))


def origins(shape, chunks):
    return itertools.product(*(range(0, size, chunk) for size, chunk in zip(shape, chunks)))


def chunk_key(coord):
    return Path('c', *map(str, coord))


def create_array(path, shape, chunks, shards=None):
    return zarr.create_array(
        str(path), shape=shape, chunks=chunks, shards=shards, dtype='<f8',
        zarr_format=3, serializer=BytesCodec(endian='little'),
        compressors=[BloscCodec(typesize=8, cname='zstd', clevel=5,
                               shuffle='shuffle', blocksize=0)],
        filters=None, fill_value=0., dimension_names=('c', 'y', 'x'),
        config={'write_empty_chunks': True},
        attributes={'experiment': '2026-11-20 paired packaging',
                    'values': 'retained float64 canonical derivative'},
    )


def pack_shards(source_dir, destination, shape, chunks):
    """Write indexed shards with identical encoded inner chunk bytes.

    Index is C-order little-endian uint64 (offset,nbytes), followed by CRC32C.
    Missing out-of-bounds inner chunks use the specification's UINT64_MAX pair.
    """
    shards = tuple(c * m for c, m in zip(chunks, SHARD_MULTIPLES))
    target = create_array(destination, shape, chunks, shards)
    source_meta = json.loads((source_dir / 'zarr.json').read_text())
    target_meta = json.loads(json.dumps(target.metadata.to_dict()))
    codec = target_meta['codecs'][0]
    assert codec['name'] == 'sharding_indexed'
    assert codec['configuration']['index_location'] == 'end'
    assert source_meta['codecs'] == codec['configuration']['codecs']
    assert codec['configuration']['index_codecs'] == [
        {'name': 'bytes', 'configuration': {'endian': 'little'}}, {'name': 'crc32c'}]
    inner_grid = tuple(math.ceil(n / c) for n, c in zip(shape, chunks))
    shard_grid = tuple(math.ceil(n / s) for n, s in zip(shape, shards))
    identity = hashlib.sha256()
    copied = 0
    for shard_coord in itertools.product(*(range(n) for n in shard_grid)):
        index = np.full((*SHARD_MULTIPLES, 2), np.iinfo(np.uint64).max, dtype='<u8')
        path = destination / chunk_key(shard_coord)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            for inner_coord in itertools.product(*(range(m) for m in SHARD_MULTIPLES)):
                coord = tuple(s * m + c for s, m, c in
                              zip(shard_coord, SHARD_MULTIPLES, inner_coord))
                if any(c >= n for c, n in zip(coord, inner_grid)):
                    continue
                data = (source_dir / chunk_key(coord)).read_bytes()
                offset = stream.tell()
                stream.write(data)
                index[inner_coord] = (offset, len(data))
                identity.update(str(coord).encode() + hashlib.sha256(data).digest())
                copied += 1
            encoded_index = index.tobytes(order='C')
            stream.write(encoded_index)
            stream.write(struct.pack('<I', google_crc32c.value(encoded_index)))
    return target, {'copied_inner_chunks': copied, 'packaging_sha256': identity.hexdigest(),
                    'inner_payload_identity': 'Byte-for-byte copy from matched unsharded v3 chunks',
                    'shard_index_bytes_per_object': INDEX_BYTES}


def storage_stats(path):
    files = [p for p in path.rglob('*') if p.is_file()]
    payload = [p for p in files if p.name != 'zarr.json']
    return {'data_objects': len(payload), 'metadata_objects': len(files) - len(payload),
            'total_objects': len(files), 'stored_bytes': sum(p.stat().st_size for p in files),
            'data_bytes': sum(p.stat().st_size for p in payload)}


def environment():
    packages = ('numpy', 'zarr', 'numcodecs', 'fsspec', 'aiohttp', 'psutil', 'ome-zarr')
    return {'captured_utc': datetime.now(timezone.utc).isoformat(),
            'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'versions': {p: importlib.metadata.version(p) for p in packages},
            'physical_memory_bytes': psutil.virtual_memory().total,
            'logical_cpu_count': psutil.cpu_count(),
            'thread_environment': {k: os.environ[k] for k in (
                'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')},
            'blosc_threads': numcodecs.blosc.get_nthreads(),
            'zarr_async_concurrency': zarr.config.get('async.concurrency'),
            'zarr_threading_max_workers': zarr.config.get('threading.max_workers'),
            'coalescing': 'Zarr 3.1.6; no 3.3 read-coalescing settings or version substitution',
            'cpu_affinity_power_background_services': 'not controlled'}


def read_cases():
    old = json.loads(HISTORICAL.read_text())
    return {name: {'selection': value['selection'], 'reference_sha256': value['reference_sha256']}
            for name, value in old['selections'].items()}


def selection(case):
    return tuple(slice(*part) if isinstance(part, list) else part for part in case['selection'])


def prepare(out):
    source = np.load(DATA / 'Beef_canonical.npy', mmap_mode='r', allow_pickle=False)
    canonical = hashlib.sha256()
    for c in range(source.shape[0]):
        canonical.update(memoryview(np.ascontiguousarray(source[c])).cast('B'))
    assert canonical.hexdigest() == '1d28e56c154fcd5f5dc1a81e0aacf9c4d228d7df574ae06521fa9b63f3a93b77'
    manifest = {'shape': list(source.shape), 'dtype': str(source.dtype),
                'canonical_logical_sha256': canonical.hexdigest(), 'arrays': {}}
    for layout, chunks in LAYOUTS.items():
        name = layout + '_unsharded'
        path = out / 'stores' / name
        path.parent.mkdir(exist_ok=True)
        a = create_array(path, source.shape, chunks)
        start = perf_counter()
        for origin in origins(source.shape, chunks):
            key = slices(origin, source.shape, chunks)
            a[key] = source[key]
        elapsed = perf_counter() - start
        manifest['arrays'][name] = {'path': str(path), 'layout': layout, 'packaging': 'unsharded',
            'inner_chunks': chunks, 'shards': None, 'metadata': a.metadata.to_dict(),
            'creation_seconds': elapsed, **storage_stats(path)}
        print(f'Created {name}: {elapsed:.1f}s', flush=True)
        name = layout + '_sharded'
        path_sharded = out / 'stores' / name
        start = perf_counter()
        a, identity = pack_shards(path, path_sharded, source.shape, chunks)
        manifest['arrays'][name] = {'path': str(path_sharded), 'layout': layout,
            'packaging': 'sharded', 'inner_chunks': chunks,
            'shards': tuple(c * m for c, m in zip(chunks, SHARD_MULTIPLES)),
            'metadata': a.metadata.to_dict(), 'creation_seconds': perf_counter() - start,
            **identity, **storage_stats(path_sharded)}
        dump(out / 'manifest.json', manifest)
        print(f'Packaged {name}', flush=True)

    # Audit every value in every output without materializing the whole cube.
    for name, entry in manifest['arrays'].items():
        a = zarr.open_array(entry['path'], mode='r')
        count = 0
        for origin in origins(source.shape, entry['inner_chunks']):
            key = slices(origin, source.shape, entry['inner_chunks'])
            actual = np.asarray(a[key])
            assert sha(actual) == sha(source[key])
            count += actual.size
        assert count == source.size
        entry['full_array_equality_verified_values'] = int(count)
        dump(out / 'manifest.json', manifest)
        print(f'Full equality passed {name}: {count:,} values', flush=True)
    return manifest


class RangeServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


class RangeHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.serve(False)

    def do_HEAD(self):
        self.serve(True)

    def serve(self, head):
        server = self.server
        with server.lock:
            operation = server.operation
        parts = Path(unquote(urlsplit(self.path).path)).parts
        path = server.root.joinpath(*parts[1:]).resolve()
        byte_range = self.headers.get('Range')
        size = path.stat().st_size if path.is_relative_to(server.root) and path.is_file() else 0
        status = 200
        start, stop = 0, size
        if not path.is_relative_to(server.root) or not path.is_file():
            status = 404
        elif byte_range:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', byte_range)
            if not match or not any(match.groups()):
                status = 416
            else:
                left, right = match.groups()
                if left:
                    start = int(left)
                    stop = min(size, int(right) + 1) if right else size
                else:
                    start = max(0, size - int(right))
                    stop = size
                if start >= size or start >= stop:
                    status = 416
                else:
                    status = 206
        if status >= 400:
            start = stop = 0
        content_range = (f'bytes {start}-{stop-1}/{size}' if status == 206
                         else f'bytes */{size}' if status == 416 else None)
        record = {'operation': operation, 'key': '/'.join(parts[1:]),
                  'method': 'HEAD' if head else 'GET', 'status': status,
                  'request_range': byte_range, 'content_range': content_range,
                  'object_bytes': size, 'start': start, 'stop': stop,
                  'body_bytes': 0 if head else stop - start}
        with server.lock:
            server.records.append(record)
        self.send_response(status)
        self.send_header('Content-Length', str(stop - start))
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Cache-Control', 'no-store')
        if content_range:
            self.send_header('Content-Range', content_range)
        self.end_headers()
        if not head and stop > start:
            try:
                with path.open('rb') as stream:
                    stream.seek(start)
                    remaining = stop - start
                    while remaining:
                        data = stream.read(min(1024 * 1024, remaining))
                        if not data:
                            raise IOError('Short file read')
                        self.wfile.write(data)
                        remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                record['connection_error'] = True


def launch_server(root):
    server = RangeServer(('127.0.0.1', 0), RangeHandler)
    server.root = Path(root).resolve()
    server.records = []
    server.lock = threading.Lock()
    server.operation = 'setup'
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f'http://127.0.0.1:{server.server_port}'


def range_probe(origin, path):
    data = Path(path).read_bytes()
    outcomes = []
    for request_range, start, stop in [('bytes=0-15', 0, 16),
                                     (f'bytes=-{INDEX_BYTES}', len(data)-INDEX_BYTES, len(data)),
                                     ('bytes=16-31', 16, 32)]:
        with urlopen(Request(origin, headers={'Range': request_range}), timeout=15) as response:
            body = response.read()
            assert response.status == 206
            assert response.headers['Content-Range'] == f'bytes {start}-{stop-1}/{len(data)}'
            assert body == data[start:stop]
            outcomes.append({'range': request_range, 'status': response.status,
                             'content_range': response.headers['Content-Range'],
                             'body_bytes': len(body), 'exact_requested_bytes': True})
    return outcomes


def remote_array(origin, name):
    fs = fsspec.filesystem('http', asynchronous=True, skip_instance_cache=True,
                           block_size=0, cache_type='none',
                           headers={'Cache-Control': 'no-cache'},
                           client_kwargs={'trust_env': False})
    store = FsspecStore(fs, read_only=True, path=f'{origin}/{name}')
    return zarr.open_array(store=store, mode='r', zarr_format=3), fs


def close_fs(fs):
    if fs._session is not None:
        from zarr.core.sync import sync
        sync(fs._session.close())


def metrics(records, packaging):
    result = {k: 0 for k in ['requests', 'metadata_requests', 'index_requests',
              'data_requests', 'whole_shard_requests', 'range_requests',
              'body_bytes', 'metadata_bytes', 'index_bytes', 'data_bytes']}
    for record in records:
        assert record['status'] in (200, 206), record
        assert not record.get('connection_error'), record
        result['requests'] += 1
        result['body_bytes'] += record['body_bytes']
        if record['request_range']:
            assert record['status'] == 206
            assert record['content_range'] == (
                f"bytes {record['start']}-{record['stop']-1}/{record['object_bytes']}")
            result['range_requests'] += 1
        if record['key'].endswith('zarr.json'):
            result['metadata_requests'] += 1
            result['metadata_bytes'] += record['body_bytes']
        elif packaging == 'sharded' and record['start'] >= record['object_bytes'] - INDEX_BYTES:
            result['index_requests'] += 1
            result['index_bytes'] += record['body_bytes']
        else:
            result['data_requests'] += 1
            result['data_bytes'] += record['body_bytes']
            if packaging == 'sharded' and record['status'] == 200:
                result['whole_shard_requests'] += 1
    return result


def measure(out, manifest, cases, blocks):
    arrays = {name: zarr.open_array(item['path'], mode='r')
              for name, item in manifest['arrays'].items()}
    keys = list(itertools.product(cases, arrays))
    rows = []
    header = ['backend', 'mode', 'case', 'configuration', 'layout', 'packaging',
              'block', 'order', 'elapsed_s', 'output_sha256']
    counts = list(metrics([], 'unsharded'))
    rng = random.Random(SEED)
    with (out / 'raw_timings.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=header + counts)
        writer.writeheader()
        for block in range(blocks):
            order = keys.copy()
            rng.shuffle(order)
            for rank, (case_name, name) in enumerate(order):
                case = cases[case_name]
                key = selection(case)
                a = arrays[name]
                warm = np.asarray(a[key]); del warm
                start = perf_counter()
                actual = np.asarray(a[key])
                elapsed = perf_counter() - start
                digest = sha(actual); del actual
                assert digest == case['reference_sha256']
                row = {'backend': 'local', 'mode': 'warm_array', 'case': case_name,
                       'configuration': name, 'layout': manifest['arrays'][name]['layout'],
                       'packaging': manifest['arrays'][name]['packaging'], 'block': block,
                       'order': rank, 'elapsed_s': elapsed, 'output_sha256': digest,
                       **{k: '' for k in counts}}
                rows.append(row); writer.writerow(row); stream.flush()
            print(f'Local paired block {block+1}/{blocks} complete', flush=True)

        server, origin = launch_server(out / 'stores')
        opened, filesystems = {}, []
        traces_path = out / 'http_request_traces.jsonl'
        try:
            shard_path = next((out / 'stores/full_spectrum_sharded/c').rglob('*'))
            while shard_path.is_dir():
                shard_path = next(shard_path.iterdir())
            probes = range_probe(f'{origin}/{shard_path.relative_to(out / "stores").as_posix()}', shard_path)
            dump(out / 'range_probe.json', probes)
            for name in arrays:
                opened[name], fs = remote_array(origin, name)
                filesystems.append(fs)
            http_keys = list(itertools.product(cases, arrays, ['open_array', 'fresh_reader']))

            def operation(case, name, mode):
                fs = None
                if mode == 'fresh_reader':
                    a, fs = remote_array(origin, name)
                else:
                    a = opened[name]
                try:
                    return np.asarray(a[selection(cases[case])])
                finally:
                    if fs is not None:
                        close_fs(fs)

            with traces_path.open('w') as trace_stream:
                for block in range(blocks):
                    order = http_keys.copy()
                    rng.shuffle(order)
                    for rank, (case_name, name, mode) in enumerate(order):
                        if mode == 'open_array':
                            server.operation = 'warmup'
                            warm = operation(case_name, name, mode); del warm
                        opid = f'{block}:{rank}:{case_name}:{name}:{mode}'
                        with server.lock:
                            server.records.clear()
                            server.operation = opid
                        start = perf_counter()
                        actual = operation(case_name, name, mode)
                        elapsed = perf_counter() - start
                        digest = sha(actual); del actual
                        assert digest == cases[case_name]['reference_sha256']
                        with server.lock:
                            records = [r.copy() for r in server.records if r['operation'] == opid]
                        assert records
                        item = manifest['arrays'][name]
                        row = {'backend': 'http', 'mode': mode, 'case': case_name,
                               'configuration': name, 'layout': item['layout'],
                               'packaging': item['packaging'], 'block': block, 'order': rank,
                               'elapsed_s': elapsed, 'output_sha256': digest,
                               **metrics(records, item['packaging'])}
                        rows.append(row); writer.writerow(row); stream.flush()
                        trace_stream.write(json.dumps({'operation': opid, 'responses': records})+'\n')
                        trace_stream.flush()
                    print(f'HTTP paired block {block+1}/{blocks} complete', flush=True)
        finally:
            for fs in filesystems:
                close_fs(fs)
            server.shutdown()
            server.server_close()
    summarize(out, rows, blocks)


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


def self_test():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        shape = (7, 11, 13)
        chunks = (3, 4, 5)
        data = np.arange(math.prod(shape), dtype='<f8').reshape(shape)
        data[0,0,0] = np.nan
        data[3,4,5] = np.inf
        u = create_array(root / 'u', shape, chunks)
        for origin in origins(shape, chunks):
            key = slices(origin, shape, chunks)
            u[key] = data[key]
        s, _ = pack_shards(root / 'u', root / 's', shape, chunks)
        assert sha(s[:]) == sha(data)
        server, origin = launch_server(root)
        fs = None
        try:
            p = root / 's/c/0/0/0'
            probe = range_probe(f'{origin}/s/c/0/0/0', p)
            remote, fs = remote_array(origin, 's')
            for key in [(0, slice(None), slice(None)),
                        (slice(None), slice(3,10), slice(4,12)),
                        (slice(None), slice(None), slice(None))]:
                assert sha(remote[key]) == sha(data[key])
            print('SELF TEST PASS: odd edges, NaN/Inf, exact payload packaging, HTTP ranges and selections')
        finally:
            if fs is not None:
                close_fs(fs)
            server.shutdown(); server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--blocks', type=int, default=30)
    parser.add_argument('--output', type=Path, default=ROOT / 'sharding_results')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.run:
        out = args.output
        out.mkdir(parents=True, exist_ok=False)
        cases = read_cases()
        dump(out / 'environment.json', environment())
        dump(out / 'protocol.json', {
            'blocks_per_backend_and_client_state': args.blocks, 'seed': SEED,
            'bootstrap_resamples': 10000, 'cases': cases,
            'shard_inner_chunk_multiples': SHARD_MULTIPLES,
            'local': 'Metadata retained; immediate identical untimed read before timed dense materialization',
            'http_open_array': 'Metadata retained; immediate identical untimed read; no fsspec payload cache',
            'http_fresh_reader': 'New HTTP filesystem/session and array metadata per call; no immediate warm read',
            'randomization': 'All selection-configuration operations shuffled within each paired block',
            'cache': 'OS cache not evicted; loopback server Cache-Control no-store; block caching disabled',
            'range_verification': 'Exact prefix, interior and suffix response-body equality; record Range/status/Content-Range for every response',
            'transport': '127.0.0.1 only; no injected latency; not deployed cloud or cold server storage',
            'output_hashing': 'SHA-256 after timing, checked against retained canonical selection manifest',
            'interval': 'Median within-block sharded/unsharded ratios; pointwise percentile paired bootstrap',
            'script_sha256': file_sha(__file__), 'historical_manifest_sha256': file_sha(HISTORICAL),
        })
        manifest = prepare(out)
        measure(out, manifest, cases, args.blocks)


if __name__ == '__main__':
    main()
