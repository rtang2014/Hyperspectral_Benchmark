"""Fresh paired Beef layout timings and full-array precision audit.

Preserves September inputs. All outputs go to a new revision directory.
"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("OME_BENCH_OUTPUT", str(ROOT)))
OUTPUT.mkdir(parents=True, exist_ok=True)
OLD = ROOT.parent / "ome_revision_2026-09-11"
DATA = Path(os.environ.get("OME_BENCH_DATA", str(ROOT.parent / "data")))
spec = importlib.util.spec_from_file_location("selection", OLD / "experiments/selection_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
SEED = 20261017


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def chunks():
    out = OUTPUT / "chunk_results"
    out.mkdir(exist_ok=False)
    write_json(out / "environment.json", bench.environment())
    ops, selections, arrays = bench.prepare_beef(DATA)
    write_json(out / "manifest.json", {"arrays": arrays, "selections": selections})
    write_json(out / "protocol.json", {
        "blocks": 30, "seed": SEED, "bootstrap_resamples": 10000,
        "cache": "Immediate identical untimed read before each timed read; OS cache not evicted",
        "unit": "Paired technical block on one machine, not independent specimens",
        "randomization": "All 51 case-condition operations shuffled within each block",
        "estimator": "Median of 30 paired within-block latency ratios",
        "interval": "Percentile paired-block bootstrap 95% interval; pointwise, not simultaneous",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "legacy_module_sha256": hashlib.sha256((OLD / "experiments/selection_benchmark.py").read_bytes()).hexdigest(),
    })
    rng = random.Random(SEED)
    rows = []
    with (out / "raw_timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "condition", "block", "order", "elapsed_s", "output_sha256"])
        writer.writeheader()
        for block in range(30):
            order = list(ops)
            rng.shuffle(order)
            for rank, (case, condition) in enumerate(order):
                call = ops[(case, condition)]
                warm = call()
                del warm
                start = perf_counter()
                output = call()
                elapsed = perf_counter() - start
                sha = bench.digest(output)
                del output
                assert sha == selections[case]["reference_sha256"]
                row = dict(case=case, condition=condition, block=block, order=rank,
                           elapsed_s=elapsed, output_sha256=sha)
                rows.append(row)
                writer.writerow(row)
                stream.flush()
            print(f"Fresh Beef block {block + 1}/30 complete", flush=True)
    summarize(rows, out)


def summarize(rows=None, out=None):
    out = out or OUTPUT / "chunk_results"
    rows = rows or list(csv.DictReader((out / "raw_timings.csv").open()))
    cases = sorted(set(r["case"] for r in rows))
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, 30, size=(10000, 30))
    results = {}
    flat = []
    for case in cases:
        times = {c: np.array([float(r["elapsed_s"]) for r in sorted(
            [r for r in rows if r["case"] == case and r["condition"] == c], key=lambda r: int(r["block"]))])
            for c in ("full_spectrum", "balanced", "shallow_spectrum")}
        assert all(len(t) == 30 for t in times.values())
        entry = {"median_ms": {c: float(np.median(t) * 1000) for c, t in times.items()}, "contrasts": {}}
        for numerator, denominator in (("full_spectrum", "shallow_spectrum"),
                                        ("balanced", "shallow_spectrum"),
                                        ("balanced", "full_spectrum")):
            ratios = times[numerator] / times[denominator]
            median = float(np.median(ratios))
            ci = np.quantile(np.median(ratios[indices], axis=1), [.025, .975]).tolist()
            name = f"{numerator}_over_{denominator}"
            entry["contrasts"][name] = {"median_ratio": median, "ci95": ci,
                                        "numerator_faster_blocks": int(np.sum(ratios < 1))}
            flat.append(dict(case=case, contrast=name, median_ratio=median,
                             ci95_low=ci[0], ci95_high=ci[1], **entry["median_ms"]))
        results[case] = entry
    write_json(out / "summary.json", {"blocks": 30, "timed_outputs": len(rows),
                                      "all_output_hashes_verified": True, "cases": results})
    with (out / "paired_intervals.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def precision():
    out = OUTPUT / "precision_results"
    out.mkdir(exist_ok=False)
    import numcodecs
    codec = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)
    results = {}
    for name, filename in bench.PYRAMIDS.items():
        group, paths, _ = bench.discover(DATA / filename)
        a = group[paths[0]]
        n = changed = nonfinite = overflow = 0
        squared = max_error = max_value = sum_error = 0.0
        f64_bytes = f32_bytes = 0
        ntiles = 0
        # Audit every value once in native chunk order, with bounded memory.
        origins = list(itertools.product(*(range(0, n, k) for n, k in zip(a.shape, a.chunks))))
        probes = set(np.linspace(0, len(origins) - 1, min(32, len(origins)), dtype=int).tolist())
        for index, origin in enumerate(origins):
                selection = tuple(slice(v, min(v+k,n)) for v,k,n in zip(origin,a.chunks,a.shape))
                block = np.asarray(a[selection])
                rounded = block.astype(np.float32).astype(np.float64)
                finite = np.isfinite(block)
                delta = rounded[finite] - block[finite]
                n += int(finite.sum())
                nonfinite += int((~finite).sum())
                changed += int(np.count_nonzero(delta))
                overflow += int(np.count_nonzero(~np.isfinite(rounded[finite])))
                if delta.size:
                    max_error = max(max_error, float(np.max(np.abs(delta))))
                    max_value = max(max_value, float(np.max(np.abs(block[finite]))))
                    squared += float(np.sum(delta * delta, dtype=np.float64))
                    sum_error += float(np.sum(delta, dtype=np.float64))
                if index in probes:
                    tile = np.ascontiguousarray(block)
                    f64_bytes += len(codec.encode(tile))
                    f32_bytes += len(codec.encode(tile.astype(np.float32)))
                    ntiles += 1
                if index % 500 == 0:
                    print(f"Precision audit {name} chunk {index}/{len(origins)}", flush=True)
        results[name] = dict(shape=list(a.shape), finite_values=n, nonfinite_values=nonfinite,
                             changed_values=changed, float32_overflow_values=overflow,
                             max_abs_error=max_error, rmse=(squared/n)**.5,
                             mean_error=sum_error/n, max_abs_source=max_value,
                             relative_max_error=max_error/max_value if max_value else 0,
                             logical_float64_bytes=int(np.prod(a.shape))*8,
                             logical_float32_bytes=int(np.prod(a.shape))*4,
                             compression_probe=dict(tiles=ntiles, shape="Native chunk, edge clipped; 32 evenly spaced chunk indices",
                                codec="Blosc Zstd 5 byte shuffle", float64_bytes=f64_bytes,
                                float32_bytes=f32_bytes,
                                interpretation="Deterministic selected-tile probe; not full-store compressed size"))
        write_json(out / "summary.json", results)
        print(f"Precision audit {name} complete: {results[name]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["chunks", "precision", "summarize"])
    args = parser.parse_args()
    globals()[args.suite]()
