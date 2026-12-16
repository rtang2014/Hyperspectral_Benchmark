#!/usr/bin/env python3
"""Supplementary, immediately warmed selection benchmark for the 2026 revision.

The timed chunk-aware baseline computes exact successive nearest-neighbour index
maps inside every call, then uses Zarr orthogonal indexing to read only source
chunks containing requested samples. It does not resample a cropped bounding box.
Run --mode validate for small synthetic mapping checks only; --mode run also
audits real data and runs randomized paired blocks. Outputs are never overwritten.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import platform
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import numcodecs
import psutil
import zarr
from ome_zarr.scale import Scaler

zarr.config.set({"async.concurrency": 4, "threading.max_workers": 4})
numcodecs.blosc.set_nthreads(1)

DEFAULT_DATA = Path(os.environ.get("OME_BENCH_DATA", str(Path(__file__).resolve().parents[2] / "data")))
PYRAMIDS = {"Beef": "Beef_fixed.ome.zarr", "Canola": "canola.ome.zarr", "Geo": "Geo.ome.zarr"}
SEED = 20260911


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def nearest_map(length, level):
    """Compose rounded output-size maps: i=floor((j+1/2)*n/floor(n/2))."""
    index = np.arange(length, dtype=np.int64)
    n = length
    for _ in range(level):
        m = n // 2
        if m < 1:
            raise ValueError("Level would have an empty spatial axis")
        index = index[((2 * np.arange(m, dtype=np.int64) + 1) * n) // (2 * m)]
        n = m
    return index


def validate_mapping():
    """Independent Scaler oracle on coordinate-coded arrays, including odd sizes."""
    checked = 0
    # Every dimension from 16 through 257, both axes and all four levels.
    # Coordinate-coded planes make coincident values unable to hide wrong maps.
    for n in range(16, 258):
        for shape in ((n, 32), (32, n)):
            plane = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
            levels = Scaler(method="nearest", max_layer=4).nearest(plane)
            for level in range(1, 5):
                expected = levels[level]
                actual = plane[np.ix_(nearest_map(shape[0], level), nearest_map(shape[1], level))]
                if not np.array_equal(actual, expected):
                    raise AssertionError(f"Coordinate mapping differs for {shape}, level {level}")
                checked += 1
    with __import__("tempfile").TemporaryDirectory() as temp:
        plane = np.arange(3 * 79 * 111, dtype=np.float64).reshape(3, 79, 111)
        plane[1, 7, 9] = np.nan
        a = zarr.open_array(temp, mode="w", shape=plane.shape, chunks=(2, 13, 17), dtype=plane.dtype)
        a[:] = plane
        for level in (2, 4):
            yi, xi = nearest_map(79, level), nearest_map(111, level)
            expected = Scaler(method="nearest", max_layer=level).nearest(plane[1])[-1]
            actual = np.asarray(a.oindex[1, yi, xi])
            assert np.array_equal(actual, expected, equal_nan=True)
    return {"coordinate_coded_plane_cases": checked, "length_range": [16, 257],
            "levels": [1, 2, 3, 4], "zarr_oindex_odd_shape_cases": 2,
            "all_exact_equal": True,
            "index_rule": "Compose i=floor((2*j+1)*n/(2*floor(n/2))) at each successive level; never use simple stride."}


def discover(path):
    root = zarr.open_group(path, mode="r")
    attrs = dict(root.attrs)
    multiscale = attrs.get("ome", attrs)["multiscales"][0]
    paths = [item["path"] for item in multiscale["datasets"]]
    return root, paths, multiscale


def metadata(array):
    return {"shape": list(array.shape), "chunks": list(array.chunks),
            "dtype": str(array.dtype), "array_metadata": array.metadata.to_dict()}


def chunk_stats(array, array_dir, indices):
    coords = []
    for selection, length, chunk in zip(indices, array.shape, array.chunks):
        if isinstance(selection, slice):
            start, stop, step = selection.indices(length)
            if step != 1:
                raise ValueError("Only contiguous slices supported; pass explicit sample indices")
            values = np.arange(start, stop, dtype=np.int64)
        elif np.isscalar(selection):
            values = np.asarray([selection], dtype=np.int64)
        else:
            values = np.asarray(selection)
        coords.append(np.unique(values // chunk).tolist())
    keys = []
    sizes = []
    missing = []
    m = array.metadata.to_dict()
    for coord in itertools.product(*coords):
        if m["zarr_format"] == 3:
            encoding = m.get("chunk_key_encoding", {})
            separator = encoding.get("configuration", {}).get("separator", "/")
            if encoding.get("name", "default") == "default":
                key = separator.join(("c", *map(str, coord)))
            else:
                key = separator.join(map(str, coord))
        else:
            key = m.get("dimension_separator", ".").join(map(str, coord))
        p = Path(array_dir) / key
        if p.is_file():
            keys.append(key)
            sizes.append(p.stat().st_size)
        else:
            missing.append(key)
    return {"chunk_count": len(keys), "payload_bytes": sum(sizes),
            "intersecting_chunk_count": int(np.prod([len(v) for v in coords])),
            "missing_fill_chunk_count": len(missing),
            "nominal_decoded_bytes": len(keys) * int(np.prod(array.chunks)) * array.dtype.itemsize,
            "chunk_keys": keys, "compressed_chunk_sizes_bytes": sizes, "missing_fill_chunk_keys": missing}


def channel_indices(array):
    n = array.shape[0]
    boundary = array.chunks[0]
    return sorted(set([0, min(n - 1, boundary - 1), min(n - 1, boundary), n // 2, n - 1]))


def crop_positions(shape, size, chunks):
    ny, nx = shape
    cy, cx = chunks
    return {"origin_aligned": (0, 0),
            "center": ((ny - size) // 2, (nx - size) // 2),
            "far_edge": (ny - size, nx - size),
            "boundary_offset": (min(cy - 1, ny - size), min(cx - 1, nx - size))}


def prepare_multiscale(data_dir):
    operations = {}
    specifications = {}
    arrays = {}
    audits = []
    for dataset, filename in PYRAMIDS.items():
        path = data_dir / filename
        root, paths, multiscale = discover(path)
        base = root[paths[0]]
        arrays[dataset] = {"path": str(path), "multiscales": multiscale,
                           "levels": {p: metadata(root[p]) for p in paths}}
        for channel in channel_indices(base):
            tasks = [("overview", 4, "full", 0, 0, root[paths[4]].shape[1], root[paths[4]].shape[2])]
            level2 = root[paths[2]]
            for position, (y0, x0) in crop_positions(level2.shape[1:], 64, level2.chunks[1:]).items():
                tasks.append(("viewport", 2, position, y0, x0, 64, 64))
            for task, level, position, y0, x0, height, width in tasks:
                stored = root[paths[level]]
                ys, xs = slice(y0, y0 + height), slice(x0, x0 + width)
                case = f"{dataset}/{task}/c{channel}/{position}"
                source_y = nearest_map(base.shape[1], level)[ys]
                source_x = nearest_map(base.shape[2], level)[xs]
                def from_stored(a=stored, c=channel, y=ys, x=xs):
                    return np.asarray(a[c, y, x])
                def full_plane(a=base, c=channel, lev=level, y=ys, x=xs):
                    return np.ascontiguousarray(Scaler(method="nearest", max_layer=lev).nearest(np.asarray(a[c, :, :]))[-1][y, x])
                def chunk_aware(a=base, c=channel, lev=level, y=ys, x=xs):
                    yi = nearest_map(a.shape[1], lev)[y]
                    xi = nearest_map(a.shape[2], lev)[x]
                    return np.asarray(a.oindex[c, yi, xi])
                conditions = {"stored": from_stored, "full_plane_successive": full_plane,
                              "chunk_aware_exact": chunk_aware}
                expected = from_stored()
                equality = {}
                for name, call in conditions.items():
                    output = call()
                    equality[name] = bool(np.array_equal(expected, output, equal_nan=True))
                    if not equality[name]:
                        raise AssertionError(f"Mismatch at {case}: {name}")
                    del output
                # Preserve and diagnose the former viewport baseline separately.
                if task == "viewport":
                    crop_y = slice(4 * y0, 4 * (y0 + height))
                    crop_x = slice(4 * x0, 4 * (x0 + width))
                    legacy = Scaler(method="nearest", max_layer=2).nearest(np.asarray(base[channel, crop_y, crop_x]))[-1]
                    legacy_y = nearest_map(4 * height, 2) + crop_y.start
                    legacy_x = nearest_map(4 * width, 2) + crop_x.start
                    audits.append({"case": case,
                                   "legacy_numeric_equal_stored": bool(np.array_equal(legacy, expected, equal_nan=True)),
                                   "legacy_coordinate_map_equal": bool(np.array_equal(legacy_y, source_y) and np.array_equal(legacy_x, source_x)),
                                   "legacy_level0_slices": [[crop_y.start, crop_y.stop], [crop_x.start, crop_x.stop]],
                                   "legacy_source_y": legacy_y.tolist(), "legacy_source_x": legacy_x.tolist(),
                                   "different_y_index_count": int(np.count_nonzero(legacy_y != source_y)),
                                   "different_x_index_count": int(np.count_nonzero(legacy_x != source_x))})
                specs = {"experiment": "multiscale", "dataset": dataset, "task": task,
                         "channel": channel, "position": position, "level": level,
                         "stored_path": paths[level], "output_slices_yx": [[ys.start, ys.stop], [xs.start, xs.stop]],
                         "source_y_indices": source_y.tolist(), "source_x_indices": source_x.tolist(),
                         "output_shape": list(expected.shape), "reference_sha256": digest(expected),
                         "exact_equal_nan_true": equality,
                         "stats": {"stored": chunk_stats(stored, path / paths[level], (channel, ys, xs)),
                                   "full_plane_successive": chunk_stats(base, path / paths[0], (channel, slice(None), slice(None))),
                                   "chunk_aware_exact": chunk_stats(base, path / paths[0], (channel, source_y, source_x))}}
                specifications[case] = specs
                for name, call in conditions.items():
                    operations[(case, name)] = call
                print(f"Validated {case}", flush=True)
    return operations, specifications, arrays, audits


def prepare_beef(data_dir):
    manifest = json.loads((data_dir / "ome_advantage_store_manifest.json").read_text())
    arrays = {}
    paths = {}
    configs = {}
    label_names = {"full-spectrum tile": "full_spectrum", "balanced": "balanced",
                   "shallow-spectrum/large-spatial tile": "shallow_spectrum"}
    for item in manifest["beef_ome_wrappers"]:
        label = label_names[item["label"]]
        wrapper = data_dir / "ome_advantage_controls" / Path(item["ome_ngff_wrapper"]).name
        root, levels, multiscale = discover(wrapper)
        arrays[label] = root[levels[0]]
        paths[label] = wrapper / levels[0]
        configs[label] = {"path": str(wrapper), "multiscales": multiscale, **metadata(arrays[label])}
    shape = next(iter(arrays.values())).shape
    canonical = np.load(data_dir / "Beef_canonical.npy", mmap_mode="r")
    if canonical.shape != shape:
        raise AssertionError(f"Unexpected canonical axis order: {canonical.shape} vs {shape}")
    selections = []
    for channel in (0, 63, 64, 255, 509):
        selections.append((f"Beef/single_band/c{channel}", "single_band", channel, "full", (channel, slice(None), slice(None))))
    for size in (64, 128, 256):
        for position, (y0, x0) in crop_positions(shape[1:], size, (256, 256)).items():
            selections.append((f"Beef/all_band_crop/s{size}/{position}", "all_band_crop", "all", position,
                               (slice(None), slice(y0, y0 + size), slice(x0, x0 + size))))
    operations = {}
    specifications = {}
    for case, task, channel, position, selection in selections:
        expected = digest(np.asarray(canonical[selection]))
        stats = {}
        equality = {}
        for label, array in arrays.items():
            def read(a=array, s=selection):
                return np.asarray(a[s])
            output = read()
            equality[label] = digest(output) == expected
            if not equality[label]:
                raise AssertionError(f"Beef canonical mismatch at {case}, {label}")
            operations[(case, label)] = read
            stats[label] = chunk_stats(array, paths[label], selection)
            del output
        specifications[case] = {"experiment": "beef_chunks", "dataset": "Beef", "task": task,
                                "channel": channel, "position": position, "reference_sha256": expected,
                                "canonical_reference": "Beef_canonical.npy (mmap slice)",
                                "selection": [int(s) if not isinstance(s, slice) else list(s.indices(n)) for s, n in zip(selection, shape)],
                                "all_exact_hash_equal": equality, "stats": stats}
        print(f"Validated {case}", flush=True)
    return operations, specifications, configs


def summarize(rows, specs, blocks):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[(row["case"], row["condition"])][row["block"]] = row["elapsed_s"]
    cases = {}
    for case, spec in specs.items():
        medians = {condition: float(np.median(list(values.values())))
                   for (case_id, condition), values in grouped.items() if case_id == case}
        result = {"experiment": spec["experiment"], "dataset": spec["dataset"], "task": spec["task"],
                  "channel": spec["channel"], "position": spec["position"], "median_seconds": medians,
                  "median_ranking": sorted(medians, key=medians.get)}
        ratios = {}
        if spec["experiment"] == "multiscale":
            pairs = [("full_plane_over_stored", "full_plane_successive", "stored"),
                     ("chunk_aware_over_stored", "chunk_aware_exact", "stored"),
                     ("full_plane_over_chunk_aware", "full_plane_successive", "chunk_aware_exact")]
        else:
            pairs = [("full_spectrum_over_shallow", "full_spectrum", "shallow_spectrum"),
                     ("balanced_over_shallow", "balanced", "shallow_spectrum")]
        for name, numerator, denominator in pairs:
            values = [grouped[(case, numerator)][b] / grouped[(case, denominator)][b] for b in range(blocks)]
            ratios[name] = {"median_paired_ratio": float(np.median(values)), "min_paired_ratio": min(values),
                            "max_paired_ratio": max(values), "numerator_faster_blocks": sum(v < 1 for v in values),
                            "denominator_faster_blocks": sum(v > 1 for v in values)}
        result["paired_ratios"] = ratios
        cases[case] = result
    groups = defaultdict(list)
    for value in cases.values():
        groups[(value["experiment"], value["dataset"], value["task"])].append(value)
    aggregates = {}
    for key, values in groups.items():
        winners = defaultdict(int)
        for value in values:
            winners[value["median_ranking"][0]] += 1
        ratios = {}
        for name in values[0]["paired_ratios"]:
            r = [v["paired_ratios"][name]["median_paired_ratio"] for v in values]
            ratios[name] = {"median_across_selections": float(np.median(r)), "range_across_selections": [min(r), max(r)]}
        aggregates["/".join(key)] = {"selection_count": len(values), "fastest_condition_counts": dict(winners),
                                     "paired_ratio_summary": ratios}
    return {"blocks": blocks, "raw_timed_rows": len(rows), "cases": cases, "aggregates": aggregates,
            "interpretation": "Exploratory immediately warmed local measurements. Min/max are observed block ranges, not confidence intervals. Ratios are paired within randomized block; conditions on each selection share output."}


def environment():
    return {"captured_utc": datetime.now(timezone.utc).isoformat(), "python_executable": sys.executable,
            "python_version": sys.version, "platform": platform.platform(),
            "memory_bytes": psutil.virtual_memory().total, "cpu_logical_count": psutil.cpu_count(),
            "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-image", "zarr", "ome-zarr", "numcodecs", "psutil")},
            "thread_environment": {n: os.environ[n] for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "zarr_async_concurrency": zarr.config.get("async.concurrency"),
            "zarr_threading_max_workers": zarr.config.get("threading.max_workers"), "blosc_nthreads": 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "run"), default="validate")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "selection_results")
    parser.add_argument("--blocks", type=int, default=5)
    args = parser.parse_args()
    validation = validate_mapping()
    print(json.dumps(validation), flush=True)
    if args.mode == "validate":
        return
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    env = environment()
    dump(out / "environment.json", env)
    dump(out / "mapping_validation.json", validation)
    operations, specs, arrays, audits = prepare_multiscale(args.data_dir)
    beef_ops, beef_specs, beef_arrays = prepare_beef(args.data_dir)
    operations.update(beef_ops)
    specs.update(beef_specs)
    dump(out / "selection_manifest.json", {"multiscale_arrays": arrays, "beef_layouts": beef_arrays, "selections": specs})
    dump(out / "legacy_viewport_audit.json", audits)
    dump(out / "protocol.json", {"seed": SEED, "blocks": args.blocks,
         "warmup": "Each timed call is immediately preceded by an identical untimed call; no cache eviction.",
         "randomization": "All selection/condition operations shuffled independently in each paired block.",
         "timing_scope": "NumPy materialization; exact-map baseline includes index-map construction; full-plane baseline includes Scaler construction and all successive levels. Metadata discovery, chunk-file size accounting, hashing, and comparisons excluded.",
         "selection_count": len(specs), "condition_count": len(operations),
         "viewport_definition": "Crop of the globally successively downsampled level2, with its exact composed coordinate map.",
         "legacy_baseline": "Prior viewport read of level0[y0*4:y1*4,x0*4:x1*4] followed by local downsampling is separately audited, never substituted for the globally defined task.",
         "source_file": str(Path(__file__).resolve()), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    rng = random.Random(SEED)
    rows = []
    fields = ["case", "experiment", "dataset", "task", "channel", "position", "condition", "block", "order", "elapsed_s", "output_sha256", "chunk_count", "payload_bytes", "nominal_decoded_bytes"]
    with (out / "raw_timings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for block in range(args.blocks):
            order = list(operations)
            rng.shuffle(order)
            for number, (case, condition) in enumerate(order):
                call = operations[(case, condition)]
                warm = call()
                del warm
                start = perf_counter()
                result = call()
                elapsed = perf_counter() - start
                sha = digest(result)
                del result
                spec = specs[case]
                if sha != spec["reference_sha256"]:
                    raise AssertionError(f"Timed output mismatch: {case}, {condition}, block{block}")
                row = {"case": case, **{key: spec[key] for key in ("experiment", "dataset", "task", "channel", "position")},
                       "condition": condition, "block": block, "order": number, "elapsed_s": elapsed,
                       "output_sha256": sha, **{key: spec["stats"][condition][key] for key in ("chunk_count", "payload_bytes", "nominal_decoded_bytes")}}
                rows.append(row)
                writer.writerow(row)
                stream.flush()
                if number % 30 == 0:
                    print(f"Timed block {block + 1}/{args.blocks}, operation {number + 1}/{len(order)}", flush=True)
            dump(out / "summary.json", summarize(rows, specs, block + 1))
    print(json.dumps({"output_directory": str(out), "timed_rows": len(rows), "all_outputs_validated": True}), flush=True)


if __name__ == "__main__":
    main()
