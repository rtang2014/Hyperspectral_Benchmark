#!/usr/bin/env python3
"""Fresh paired comparison with the original, validated viewport ROI baseline.

Run after selection_benchmark.py. Uses each dataset's five channels and centered
64x64 level2 selection; three methods, five blocks, immediate identical warmup.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path
from time import perf_counter

import selection_benchmark as s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-results", type=Path, default=Path(__file__).parent / "selection_results")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "roi_comparison_results")
    parser.add_argument("--data-dir", type=Path,
                        default=Path(os.environ["OME_BENCH_DATA"]) if os.environ.get("OME_BENCH_DATA") else None,
                        help="Rebase archived manifest store paths by filename beneath this directory; defaults to OME_BENCH_DATA, then recorded paths.")
    parser.add_argument("--blocks", type=int, default=5)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.main_results / "selection_manifest.json").read_text())
    audits = {item["case"]: item for item in json.loads((args.main_results / "legacy_viewport_audit.json").read_text())}
    operations = {}
    specs = {}
    for case, source_spec in manifest["selections"].items():
        if source_spec["experiment"] != "multiscale" or source_spec["task"] != "viewport" or source_spec["position"] != "center":
            continue
        assert audits[case]["legacy_coordinate_map_equal"]
        assert audits[case]["legacy_numeric_equal_stored"]
        dataset = source_spec["dataset"]
        path = Path(manifest["multiscale_arrays"][dataset]["path"])
        if args.data_dir is not None:
            path = args.data_dir / path.name
        root, paths, _ = s.discover(path)
        base, stored = root[paths[0]], root[paths[2]]
        channel = source_spec["channel"]
        ys, xs = (slice(*pair) for pair in source_spec["output_slices_yx"])
        by, bx = slice(4 * ys.start, 4 * ys.stop), slice(4 * xs.start, 4 * xs.stop)
        def roi(a=base, c=channel, y=by, x=bx):
            return s.np.asarray(s.Scaler(method="nearest", max_layer=2).nearest(s.np.asarray(a[c, y, x]))[-1])
        def exact(a=base, c=channel, y=ys, x=xs):
            yi = s.nearest_map(a.shape[1], 2)[y]
            xi = s.nearest_map(a.shape[2], 2)[x]
            return s.np.asarray(a.oindex[c, yi, xi])
        def direct(a=stored, c=channel, y=ys, x=xs):
            return s.np.asarray(a[c, y, x])
        specs[case] = source_spec
        specs[case]["stats"].pop("full_plane_successive")
        specs[case]["stats"]["roi_successive"] = s.chunk_stats(base, path / paths[0], (channel, by, bx))
        specs[case]["roi_level0_slices_yx"] = [[by.start, by.stop], [bx.start, bx.stop]]
        for condition, call in {"roi_successive": roi, "chunk_aware_exact": exact, "stored": direct}.items():
            assert s.digest(call()) == source_spec["reference_sha256"]
            operations[(case, condition)] = call
    s.dump(out / "protocol.json", {"blocks": args.blocks, "seed": 20260912, "selection_count": len(specs),
            "data_directory_override": str(args.data_dir.resolve()) if args.data_dir is not None else None,
            "warm_policy": "Immediate identical untimed call before each timed call; no cache eviction.",
            "timing_scope": "ROI baseline includes reading256x256 source region and Scaler creation/two successive nearest resamplings. Exact baseline includes global index-map construction and Zarr oindex. Stored baseline directly reads centered64x64 level2 output. Discovery, file sizes, comparisons and hashing excluded.",
            "correctness": "Legacy ROI/global exact coordinate maps proven equal for every selected case, plus exact SHA-256 output equality checked before timing and after every timed call.",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "shared_module_sha256": hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest()})
    s.dump(out / "selection_manifest.json", specs)
    s.dump(out / "environment.json", s.environment())
    rng = random.Random(20260912)
    rows = []
    fields = ["case", "dataset", "channel", "condition", "block", "order", "elapsed_s", "output_sha256", "chunk_count", "payload_bytes"]
    with (out / "raw_timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for block in range(args.blocks):
            keys = list(operations)
            rng.shuffle(keys)
            for order, (case, condition) in enumerate(keys):
                call = operations[(case, condition)]
                warm = call()
                del warm
                start = perf_counter()
                result = call()
                elapsed = perf_counter() - start
                sha = s.digest(result)
                del result
                spec = specs[case]
                assert sha == spec["reference_sha256"]
                row = {"case": case, "dataset": spec["dataset"], "channel": spec["channel"], "condition": condition,
                       "block": block, "order": order, "elapsed_s": elapsed, "output_sha256": sha,
                       "chunk_count": spec["stats"][condition]["chunk_count"], "payload_bytes": spec["stats"][condition]["payload_bytes"]}
                writer.writerow(row)
                stream.flush()
                rows.append(row)
            print(f"ROI paired comparison block {block + 1}/{args.blocks} complete", flush=True)
    grouped = s.defaultdict(dict)
    for row in rows:
        grouped[(row["case"], row["condition"])][row["block"]] = row["elapsed_s"]
    cases = {}
    for case, spec in specs.items():
        medians = {condition: float(s.np.median(list(grouped[(case, condition)].values()))) for condition in ("stored", "roi_successive", "chunk_aware_exact")}
        ratios = {}
        for label, a, b in (("roi_over_stored", "roi_successive", "stored"), ("exact_over_stored", "chunk_aware_exact", "stored"), ("roi_over_exact", "roi_successive", "chunk_aware_exact")):
            values = [grouped[(case, a)][block] / grouped[(case, b)][block] for block in range(args.blocks)]
            ratios[label] = {"median_paired_ratio": float(s.np.median(values)), "min_paired_ratio": min(values), "max_paired_ratio": max(values)}
        cases[case] = {"dataset": spec["dataset"], "channel": spec["channel"], "median_seconds": medians, "paired_ratios": ratios}
    aggregates = {}
    for dataset in s.PYRAMIDS:
        values = [v for v in cases.values() if v["dataset"] == dataset]
        aggregates[dataset] = {}
        for label in values[0]["paired_ratios"]:
            ratios = [v["paired_ratios"][label]["median_paired_ratio"] for v in values]
            aggregates[dataset][label] = {"median_across_channels": float(s.np.median(ratios)), "range_across_channels": [min(ratios), max(ratios)]}
    s.dump(out / "summary.json", {"cases": cases, "aggregates": aggregates, "timed_rows": len(rows), "all_exact_equal": True})
    print(json.dumps({"output": str(out), "timed_rows": len(rows), "all_exact_equal": True}), flush=True)


if __name__ == "__main__":
    main()
