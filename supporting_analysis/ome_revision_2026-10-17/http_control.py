"""Read-only loopback HTTP control with observed payload bytes and requests.

This is a local transport experiment, not an S3 or WAN benchmark. Server-side
filesystem caches remain uncontrolled. No empirical data leave this computer.
"""
from __future__ import annotations
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import csv
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote, urlsplit

import fsspec
import numpy as np
import zarr
from zarr.storage import FsspecStore
from benchmark_revision import ROOT, OUTPUT, DATA, bench, write_json, SEED


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    records = []
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.serve(False)

    def do_HEAD(self):
        self.serve(True)

    def serve(self, head):
        parts = Path(unquote(urlsplit(self.path).path)).parts[1:]
        if len(parts) < 3 or parts[0] not in bench.PYRAMIDS or ".." in parts:
            self.send_error(404)
            return
        root = (DATA / bench.PYRAMIDS[parts[0]]).resolve()
        path = root.joinpath(*parts[1:]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        start, stop = 0, len(data)
        byte_range = self.headers.get("Range")
        if byte_range:
            left, right = byte_range.removeprefix("bytes=").split("-")
            start = int(left) if left else max(0, len(data) - int(right))
            stop = min(len(data), int(right) + 1) if left and right else len(data)
        body = data[start:stop]
        self.send_response(206 if byte_range else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if byte_range:
            self.send_header("Content-Range", f"bytes {start}-{stop-1}/{len(data)}")
        self.end_headers()
        if not head:
            self.wfile.write(body)
        with self.lock:
            self.records.append(dict(key="/".join(parts), method="HEAD" if head else "GET",
                                     body_bytes=0 if head else len(body), range=byte_range))


def main():
    out = OUTPUT / "http_results"
    out.mkdir(exist_ok=False)
    write_json(out / "environment.json", {**bench.environment(), "fsspec": fsspec.__version__})
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    selections = {}
    arrays = {}
    filesystems = []

    def open_remote(dataset, level, fresh=False):
        fs = fsspec.filesystem("http", asynchronous=True, skip_instance_cache=True,
                               block_size=0, cache_type="none", headers={"Cache-Control": "no-cache"},
                               client_kwargs={"trust_env": False})
        if not fresh:
            filesystems.append(fs)
        store = FsspecStore(fs, read_only=True, path=f"{origin}/{dataset}/{level}")
        return zarr.open_array(store=store, mode="r", zarr_format=3), fs

    def close_fs(fs):
        if fs._session is not None:
            from zarr.core.sync import sync
            sync(fs._session.close())

    try:
        for dataset, filename in bench.PYRAMIDS.items():
            root, paths, _ = bench.discover(DATA / filename)
            for level in (0, 2, 4):
                arrays[(dataset, level)], _ = open_remote(dataset, level)
            for task, level in (("overview", 4), ("viewport", 2)):
                target = root[paths[level]]
                if task == "overview":
                    ys, xs = slice(0, target.shape[1]), slice(0, target.shape[2])
                else:
                    y = (target.shape[1]-64)//2
                    x = (target.shape[2]-64)//2
                    ys, xs = slice(y, y+64), slice(x, x+64)
                expected = np.asarray(target[0, ys, xs])
                selections[f"{dataset}/{task}"] = dict(dataset=dataset, task=task, level=level,
                    ys=ys, xs=xs, sha=bench.digest(expected))

        def operation(case, condition, mode):
            s = selections[case]
            level = s["level"] if condition == "stored" else 0
            fs = None
            if mode == "fresh_reader":
                a, fs = open_remote(s["dataset"], level, fresh=True)
            else:
                a = arrays[(s["dataset"], level)]
            try:
                if condition == "stored":
                    return np.asarray(a[0, s["ys"], s["xs"]])
                yi = bench.nearest_map(a.shape[1], s["level"])[s["ys"]]
                xi = bench.nearest_map(a.shape[2], s["level"])[s["xs"]]
                return np.asarray(a.oindex[0, yi, xi])
            finally:
                if fs is not None:
                    close_fs(fs)

        keys = [(case, condition, mode) for case in selections for condition in ("stored", "exact")
                for mode in ("open_array", "fresh_reader")]
        for key in keys:
            assert bench.digest(operation(*key)) == selections[key[0]]["sha"]
        write_json(out / "protocol.json", dict(blocks=30, seed=SEED,
            backend="HTTP/1.1 loopback; read-only existing empirical Zarr v3 chunk objects",
            cache="No fsspec payload/block cache; server Cache-Control no-store; server OS cache not evicted",
            open_array="Array metadata already opened; immediately identical untimed read",
            fresh_reader="New HTTP filesystem and session plus array metadata opening per call; no immediate warm call",
            boundary="Fresh reader is cold client state only, not cold server storage; no S3/WAN inference",
            timing="Dense materialization; fresh_reader also includes metadata open and session close",
            request_count="Observed successful GET/HEAD responses; bytes exclude headers and TCP overhead",
            selections={k:{**{x:y for x,y in v.items() if x not in ("ys","xs")},
                           "ys":[v["ys"].start,v["ys"].stop], "xs":[v["xs"].start,v["xs"].stop]}
                        for k,v in selections.items()}))
        rng = random.Random(SEED)
        rows = []
        traces = []
        with (out / "raw_timings.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["case","condition","mode","block","order",
                    "elapsed_s","requests","metadata_requests","payload_requests","body_bytes","payload_bytes","output_sha256"])
            writer.writeheader()
            for block in range(30):
                order = keys.copy()
                rng.shuffle(order)
                for rank, (case, condition, mode) in enumerate(order):
                    if mode == "open_array":
                        warm = operation(case, condition, mode)
                        del warm
                    with Handler.lock:
                        Handler.records.clear()
                    start = perf_counter()
                    output = operation(case, condition, mode)
                    elapsed = perf_counter() - start
                    sha = bench.digest(output)
                    del output
                    assert sha == selections[case]["sha"]
                    with Handler.lock:
                        trace = list(Handler.records)
                    payload = [r for r in trace if "/c/" in r["key"]]
                    row = dict(case=case,condition=condition,mode=mode,block=block,order=rank,
                               elapsed_s=elapsed,requests=len(trace),metadata_requests=len(trace)-len(payload),
                               payload_requests=len(payload),body_bytes=sum(r["body_bytes"] for r in trace),
                               payload_bytes=sum(r["body_bytes"] for r in payload),output_sha256=sha)
                    rows.append(row)
                    writer.writerow(row)
                    stream.flush()
                    traces.append(dict(case=case,condition=condition,mode=mode,block=block,requests=trace))
                print(f"HTTP control block {block+1}/30 complete", flush=True)
        result = {}
        boot = np.random.default_rng(SEED).integers(0,30,(10000,30))
        for case in selections:
            for mode in ("open_array","fresh_reader"):
                grouped = {c: sorted([r for r in rows if r["case"]==case and r["mode"]==mode and r["condition"]==c],key=lambda r:r["block"])
                           for c in ("stored","exact")}
                ratios = np.array([r["elapsed_s"] for r in grouped["exact"]])/np.array([r["elapsed_s"] for r in grouped["stored"]])
                result[f"{case}/{mode}"] = dict(median_paired_ratio=float(np.median(ratios)),
                    ci95=np.quantile(np.median(ratios[boot],axis=1),[.025,.975]).tolist(),
                    conditions={c:{k:float(np.median([r[k] for r in rr])) for k in
                                  ("elapsed_s","requests","payload_requests","payload_bytes","metadata_requests")}
                                for c,rr in grouped.items()})
        write_json(out / "summary.json", dict(timed_outputs=len(rows),all_hashes_match=True,cases=result))
        write_json(out / "request_traces.json", traces)
    finally:
        for fs in filesystems:
            close_fs(fs)
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
