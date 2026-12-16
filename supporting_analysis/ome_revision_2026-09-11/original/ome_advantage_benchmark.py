#!/usr/bin/env python3
"""Run the OME-NGFF component, multiscale, and out-of-core benchmarks.

The benchmark deliberately distinguishes array-layer effects from OME-NGFF
effects.  Plain and OME-bearing pyramid groups use hard-linked chunk payloads;
stored overview and viewport outputs are compared with exact nearest-neighbour
recomputation from level 0; and the Beef chunk ablation uses genuine OME-NGFF
wrappers whose compressed chunk payloads are hard-linked to the controls.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import resource
import subprocess
import sys
from itertools import product
from pathlib import Path
from time import perf_counter, process_time
from typing import Any, Callable

import numpy as np
import psutil
import zarr
from ome_zarr.io import parse_url
from ome_zarr.reader import Reader
from ome_zarr.scale import Scaler


BASE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BASE_DIR / "ome_advantage_store_manifest.json"
RAW_PATH = BASE_DIR / "ome_advantage_raw_timings.csv"
PROTOCOL_PATH = BASE_DIR / "ome_advantage_protocol.json"
GEO_RESULTS_PATH = BASE_DIR / "ome_advantage_geo_out_of_core.json"

PYRAMIDS = {
    "Beef": BASE_DIR / "Beef_fixed.ome.zarr",
    "Canola": BASE_DIR / "canola.ome.zarr",
    "Geo": BASE_DIR / "Geo.ome.zarr",
}

EXPECTED_HASHES = {
    "Beef": "1d28e56c154fcd5f5dc1a81e0aacf9c4d228d7df574ae06521fa9b63f3a93b77",
    "Canola": "695dfb23121407584b5d335c845c8f56e92ed72b804fd1e61243fbf69cc6171e",
    "Geo": "44ad604090ba144eec17226986c011cca9a9d3e35677c79aaaf1343cf330c9aa",
}

METADATA_BLOCKS = 500
IO_BLOCKS = 30
GEO_TIMED_RUNS = 3
SEED = 20260811


def json_dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def sha256_array(array: np.ndarray) -> str:
    dense = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(dense).cast("B")).hexdigest()


def timed(call: Callable[[], Any]) -> tuple[float, Any]:
    start = perf_counter()
    result = call()
    return perf_counter() - start, result


def discover_ome(path: Path) -> tuple[Any, dict[str, Any]]:
    location = parse_url(str(path), mode="r")
    if location is None:
        raise RuntimeError(f"Could not parse {path}")
    nodes = list(Reader(location)())
    if len(nodes) != 1:
        raise RuntimeError(f"Expected one image node in {path}, found {len(nodes)}")
    node = nodes[0]
    metadata = {
        "levels": len(node.data),
        "shapes": [list(item.shape) for item in node.data],
        "axes": node.metadata.get("axes"),
        "coordinate_transformations": node.metadata.get("coordinateTransformations"),
    }
    return node, metadata


def ngff_layout(path: Path) -> tuple[Any, list[str], list[dict[str, Any]], list[Any]]:
    """Discover ordered array paths, axes, and transforms from NGFF metadata."""
    root = zarr.open_group(path, mode="r")
    attrs = dict(root.attrs)
    ome = attrs.get("ome")
    if isinstance(ome, dict):
        multiscales = ome.get("multiscales")
    else:
        # NGFF 0.4 stores place multiscales at the root attribute level.
        multiscales = attrs.get("multiscales")
    if not isinstance(multiscales, list) or len(multiscales) != 1:
        raise RuntimeError(f"Expected one NGFF multiscales entry in {path}")
    multiscale = multiscales[0]
    datasets = multiscale.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise RuntimeError(f"NGFF datasets are absent in {path}")
    level_paths = [str(item["path"]) for item in datasets]
    axes = list(multiscale.get("axes", []))
    transforms = [item.get("coordinateTransformations", []) for item in datasets]
    return root, level_paths, axes, transforms


def metadata_direct(array_path: Path) -> dict[str, Any]:
    arr = zarr.open_array(array_path, mode="r")
    return {
        "base_shape": list(arr.shape),
        "base_dtype": str(arr.dtype),
        "base_chunks": list(arr.chunks),
        "known_array_path_required": True,
        "axes": None,
        "coordinate_transformations": None,
    }


def metadata_generic_group(path: Path) -> dict[str, Any]:
    root = zarr.open_group(path, mode="r")
    keys = sorted(root.array_keys(), key=lambda item: int(item) if item.isdigit() else item)
    base = root[keys[0]]
    return {
        "numeric_array_paths": keys,
        "base_shape": list(base.shape),
        "base_dtype": str(base.dtype),
        "base_chunks": list(base.chunks),
        "axes": None,
        "coordinate_transformations": None,
        "level_order_and_scale_semantics": "not defined by generic Zarr",
    }


def metadata_ome(path: Path) -> dict[str, Any]:
    _, metadata = discover_ome(path)
    return metadata


def file_payload_stats(array_dir: Path, selection: tuple[int, slice, slice]) -> dict[str, int]:
    """Return compressed chunk-file count and bytes intersecting a 3-D selection."""
    arr = zarr.open_array(array_dir, mode="r")
    chunks = tuple(int(v) for v in arr.chunks)
    shape = tuple(int(v) for v in arr.shape)
    band, y_slice, x_slice = selection
    if band < 0:
        band += shape[0]
    if not 0 <= band < shape[0]:
        raise IndexError(band)

    def indices(item: slice, length: int, chunk: int) -> range:
        start, stop, step = item.indices(length)
        if step != 1:
            raise ValueError("Only unit-stride slices are supported for byte accounting")
        if stop <= start:
            return range(0)
        return range(start // chunk, (stop - 1) // chunk + 1)

    c_indices = [band // chunks[0]]
    y_indices = indices(y_slice, shape[1], chunks[1])
    x_indices = indices(x_slice, shape[2], chunks[2])
    zarr_format = int(getattr(arr.metadata, "zarr_format", 3))
    files: list[Path] = []
    for c_idx, y_idx, x_idx in product(c_indices, y_indices, x_indices):
        if zarr_format == 3:
            chunk_file = array_dir / "c" / str(c_idx) / str(y_idx) / str(x_idx)
        else:
            chunk_file = array_dir / f"{c_idx}.{y_idx}.{x_idx}"
        if chunk_file.exists():
            files.append(chunk_file)
    return {
        "chunk_count": len(files),
        "payload_bytes": sum(path.stat().st_size for path in files),
    }


def whole_array_payload_stats(array_dir: Path) -> dict[str, int]:
    arr = zarr.open_array(array_dir, mode="r")
    zarr_format = int(getattr(arr.metadata, "zarr_format", 3))
    if zarr_format == 3:
        files = [p for p in (array_dir / "c").rglob("*") if p.is_file()]
    else:
        files = [
            p
            for p in array_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".z")
        ]
    return {
        "chunk_count": len(files),
        "payload_bytes": sum(path.stat().st_size for path in files),
    }


def matched_pyramid_paths() -> dict[str, dict[str, Path]]:
    manifest = json.loads(MANIFEST_PATH.read_text())
    result: dict[str, dict[str, Path]] = {}
    for item in manifest["matched_v3_controls"]:
        plain = next(
            control
            for control in item["controls"]
            if control["scale_scope"] == "pyramid"
            and control["semantic_layer"] == "plain Zarr"
        )
        result[item["dataset"]] = {
            "plain": Path(plain["path"]),
            "ome": Path(item["ome_pyramid"]),
        }
    return result


def benchmark_metadata(rows: list[dict[str, Any]]) -> None:
    for dataset, paths in matched_pyramid_paths().items():
        ome_path = paths["ome"]
        _, level_paths, _, _ = ngff_layout(ome_path)
        operations: dict[str, Callable[[], dict[str, Any]]] = {
            "direct-known-array": lambda p=ome_path / level_paths[0]: metadata_direct(p),
            "plain-pyramid-generic": lambda p=paths["plain"]: metadata_generic_group(p),
            "ome-pyramid-generic": lambda p=ome_path: metadata_generic_group(p),
            "ome-ngff-discovery": lambda p=ome_path: metadata_ome(p),
        }
        for operation in operations.values():
            operation()
        rng = random.Random(SEED + sum(map(ord, dataset)))
        for block in range(METADATA_BLOCKS):
            order = list(operations)
            rng.shuffle(order)
            for condition in order:
                elapsed, result = timed(operations[condition])
                signature = hashlib.sha256(
                    json.dumps(result, sort_keys=True).encode("utf-8")
                ).hexdigest()
                rows.append(
                    {
                        "experiment": "metadata",
                        "dataset": dataset,
                        "task": "open-and-inspect",
                        "condition": condition,
                        "block": block,
                        "elapsed_s": elapsed,
                        "output_sha256": signature,
                        "payload_bytes": "",
                        "chunk_count": "",
                        "output_shape": "",
                        "notes": (
                            "warm local metadata; randomized paired block; plain and OME "
                            "pyramids have copied array metadata and hard-linked chunks"
                        ),
                    }
                )


def multiscale_operations(dataset: str, path: Path) -> dict[str, dict[str, Any]]:
    root, level_paths, axes, transformations = ngff_layout(path)
    if len(level_paths) < 5:
        raise AssertionError(f"Expected at least five NGFF levels for {dataset}")
    level0_path = level_paths[0]
    level2_path = level_paths[2]
    level4_path = level_paths[4]
    level0 = root[level0_path]
    level2 = root[level2_path]
    level4 = root[level4_path]
    band = 0
    overview_scaler = Scaler(method="nearest", max_layer=4)
    viewport_scaler = Scaler(method="nearest", max_layer=2)

    viewport_size = 64
    y0 = (int(level2.shape[1]) - viewport_size) // 2
    x0 = (int(level2.shape[2]) - viewport_size) // 2
    y1 = y0 + viewport_size
    x1 = x0 + viewport_size
    source_y = slice(y0 * 4, y1 * 4)
    source_x = slice(x0 * 4, x1 * 4)

    def overview_on_demand() -> np.ndarray:
        base_band = np.asarray(level0[band, :, :])
        return np.asarray(overview_scaler.nearest(base_band)[-1])

    def overview_stored() -> np.ndarray:
        return np.asarray(level4[band, :, :])

    def viewport_on_demand() -> np.ndarray:
        base_region = np.asarray(level0[band, source_y, source_x])
        return np.asarray(viewport_scaler.nearest(base_region)[-1])

    def viewport_stored() -> np.ndarray:
        return np.asarray(level2[band, y0:y1, x0:x1])

    operations = {
        "overview": {
            "level0-on-demand": overview_on_demand,
            "stored-level4": overview_stored,
        },
        "viewport": {
            "level0-on-demand": viewport_on_demand,
            "stored-level2": viewport_stored,
        },
    }

    expected_overview = overview_stored()
    computed_overview = overview_on_demand()
    if not np.array_equal(expected_overview, computed_overview, equal_nan=True):
        raise AssertionError(f"Stored overview differs from exact recomputation for {dataset}")
    expected_viewport = viewport_stored()
    computed_viewport = viewport_on_demand()
    if not np.array_equal(expected_viewport, computed_viewport, equal_nan=True):
        raise AssertionError(f"Stored viewport differs from exact recomputation for {dataset}")

    operations["overview"]["level0-on-demand-stats"] = file_payload_stats(
        path / level0_path, (band, slice(None), slice(None))
    )
    operations["overview"]["stored-level4-stats"] = file_payload_stats(
        path / level4_path, (band, slice(None), slice(None))
    )
    operations["viewport"]["level0-on-demand-stats"] = file_payload_stats(
        path / level0_path, (band, source_y, source_x)
    )
    operations["viewport"]["stored-level2-stats"] = file_payload_stats(
        path / level2_path, (band, slice(y0, y1), slice(x0, x1))
    )
    operations["metadata"] = {
        "band": band,
        "band_semantics": "spectral/channel index; wavelength coordinate not assumed",
        "level_paths_discovered_from_ngff": level_paths,
        "axes_discovered_from_ngff": axes,
        "coordinate_transformations_discovered_from_ngff": transformations,
        "level_chunks": [list(root[level].chunks) for level in level_paths],
        "timing_scope": (
            "array materialization and on-demand resampling only; NGFF path discovery "
            "performed once during benchmark setup"
        ),
        "viewport_level": 2,
        "viewport_output_shape": list(expected_viewport.shape),
        "viewport_level2_slices": {"y": [y0, y1], "x": [x0, x1]},
        "viewport_level0_slices": {
            "y": [source_y.start, source_y.stop],
            "x": [source_x.start, source_x.stop],
        },
        "overview_output_shape": list(expected_overview.shape),
        "exact_overview_match": True,
        "exact_viewport_match": True,
    }
    return operations


def benchmark_multiscale(rows: list[dict[str, Any]]) -> dict[str, Any]:
    all_operations = {
        dataset: multiscale_operations(dataset, path)
        for dataset, path in PYRAMIDS.items()
    }
    conditions: list[tuple[str, str, str]] = []
    for dataset, tasks in all_operations.items():
        for task in ("overview", "viewport"):
            for condition in tasks[task]:
                if not condition.endswith("-stats"):
                    conditions.append((dataset, task, condition))

    rng = random.Random(SEED + 1000)
    for block in range(IO_BLOCKS):
        order = conditions.copy()
        rng.shuffle(order)
        for dataset, task, condition in order:
            call = all_operations[dataset][task][condition]
            warm = call()
            del warm
            elapsed, result = timed(call)
            digest = sha256_array(result)
            stats = all_operations[dataset][task][condition + "-stats"]
            rows.append(
                {
                    "experiment": "multiscale",
                    "dataset": dataset,
                    "task": task,
                    "condition": condition,
                    "block": block,
                    "elapsed_s": elapsed,
                    "output_sha256": digest,
                    "payload_bytes": stats["payload_bytes"],
                    "chunk_count": stats["chunk_count"],
                    "output_shape": "x".join(map(str, result.shape)),
                    "notes": "immediate identical untimed read before timed read",
                }
            )
            del result

    for dataset in PYRAMIDS:
        for task in ("overview", "viewport"):
            hashes = {
                row["output_sha256"]
                for row in rows
                if row["experiment"] == "multiscale"
                and row["dataset"] == dataset
                and row["task"] == task
            }
            if len(hashes) != 1:
                raise AssertionError(f"Task checksum mismatch: {dataset} {task}")
    return {dataset: operations["metadata"] for dataset, operations in all_operations.items()}


def load_beef_wrappers() -> dict[str, Path]:
    manifest = json.loads(MANIFEST_PATH.read_text())
    return {
        item["label"]: Path(item["ome_ngff_wrapper"])
        for item in manifest["beef_ome_wrappers"]
    }


def benchmark_beef_chunks(rows: list[dict[str, Any]]) -> dict[str, Any]:
    wrappers = load_beef_wrappers()
    arrays: dict[str, Any] = {}
    array_dirs: dict[str, Path] = {}
    for label, path in wrappers.items():
        node, metadata = discover_ome(path)
        if metadata["levels"] != 1:
            raise AssertionError(f"Expected one OME level for {label}")
        root, level_paths, _, _ = ngff_layout(path)
        arrays[label] = root[level_paths[0]]
        array_dirs[label] = path / level_paths[0]

    shape = tuple(int(v) for v in next(iter(arrays.values())).shape)
    band = 0
    crop_size = 128
    y0 = (shape[1] - crop_size) // 2
    x0 = (shape[2] - crop_size) // 2
    crop_selection = (slice(None), slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))

    operations: dict[tuple[str, str], Callable[[], np.ndarray]] = {}
    stats: dict[tuple[str, str], dict[str, int]] = {}
    for label, array in arrays.items():
        operations[(label, "single-band")] = lambda a=array: np.asarray(a[band, :, :])
        operations[(label, "all-band-crop")] = lambda a=array: np.asarray(a[crop_selection])
        stats[(label, "single-band")] = file_payload_stats(
            array_dirs[label], (band, slice(None), slice(None))
        )
        # The byte-accounting helper accepts one spectral index; enumerate all
        # unique crop-intersecting chunks directly for the all-band selection.
        arr = arrays[label]
        chunks = tuple(int(v) for v in arr.chunks)
        files: set[Path] = set()
        for spectral_chunk in range((shape[0] + chunks[0] - 1) // chunks[0]):
            representative_band = spectral_chunk * chunks[0]
            one = crop_chunk_files(
                array_dirs[label],
                representative_band,
                crop_selection[1],
                crop_selection[2],
            )
            files.update(one)
        stats[(label, "all-band-crop")] = {
            "chunk_count": len(files),
            "payload_bytes": sum(path.stat().st_size for path in files),
        }

    for task in ("single-band", "all-band-crop"):
        expected: str | None = None
        for label in arrays:
            digest = sha256_array(operations[(label, task)]())
            expected = expected or digest
            if digest != expected:
                raise AssertionError(f"Beef wrapper mismatch for {task}: {label}")

    rng = random.Random(SEED + 2000)
    keys = list(operations)
    for block in range(IO_BLOCKS):
        order = keys.copy()
        rng.shuffle(order)
        for label, task in order:
            call = operations[(label, task)]
            warm = call()
            del warm
            elapsed, result = timed(call)
            digest = sha256_array(result)
            byte_stats = stats[(label, task)]
            rows.append(
                {
                    "experiment": "beef-chunks",
                    "dataset": "Beef",
                    "task": task,
                    "condition": label,
                    "block": block,
                    "elapsed_s": elapsed,
                    "output_sha256": digest,
                    "payload_bytes": byte_stats["payload_bytes"],
                    "chunk_count": byte_stats["chunk_count"],
                    "output_shape": "x".join(map(str, result.shape)),
                    "notes": "genuine OME-NGFF wrapper; immediate identical warm read",
                }
            )
            del result
    return {
        "band": band,
        "crop_size": crop_size,
        "crop_slices": {"y": [y0, y0 + crop_size], "x": [x0, x0 + crop_size]},
        "exact_task_checksums_across_wrappers": True,
    }


def crop_chunk_files(
    array_dir: Path, band: int, y_slice: slice, x_slice: slice
) -> set[Path]:
    arr = zarr.open_array(array_dir, mode="r")
    chunks = tuple(int(v) for v in arr.chunks)
    shape = tuple(int(v) for v in arr.shape)

    def chunk_range(item: slice, length: int, chunk: int) -> range:
        start, stop, step = item.indices(length)
        if step != 1 or stop <= start:
            raise ValueError("Invalid crop slice")
        return range(start // chunk, (stop - 1) // chunk + 1)

    c_idx = band // chunks[0]
    files = set()
    for y_idx in chunk_range(y_slice, shape[1], chunks[1]):
        for x_idx in chunk_range(x_slice, shape[2], chunks[2]):
            path = array_dir / f"{c_idx}.{y_idx}.{x_idx}"
            if path.exists():
                files.add(path)
    return files


def geo_worker(validate_hash: bool) -> dict[str, Any]:
    process = psutil.Process(os.getpid())
    path = PYRAMIDS["Geo"]
    start_wall = perf_counter()
    start_cpu = process_time()
    discovery_start = perf_counter()
    root, level_paths, axes, transformations = ngff_layout(path)
    discovery_s = perf_counter() - discovery_start
    if len(level_paths) != 5:
        raise AssertionError("Geo pyramid discovery failed")
    array = root[level_paths[0]]
    shape = tuple(int(v) for v in array.shape)
    band_block = int(array.chunks[0])
    sums = np.empty(shape[0], dtype=np.float64)
    logical_hash = hashlib.sha256() if validate_hash else None
    peak_rss = process.memory_info().rss
    for b0 in range(0, shape[0], band_block):
        b1 = min(shape[0], b0 + band_block)
        block = np.asarray(array[b0:b1, :, :])
        sums[b0:b1] = block.sum(axis=(1, 2), dtype=np.float64)
        if logical_hash is not None:
            logical_hash.update(memoryview(np.ascontiguousarray(block)).cast("B"))
        peak_rss = max(peak_rss, process.memory_info().rss)
        del block
    means = sums / float(shape[1] * shape[2])
    wall_s = perf_counter() - start_wall
    cpu_s = process_time() - start_cpu
    high_water_native = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    high_water_bytes = int(high_water_native if sys.platform == "darwin" else high_water_native * 1024)
    peak_rss = max(peak_rss, high_water_bytes)
    result = {
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "ngff_path_discovery_s": discovery_s,
        "ngff_level0_path": level_paths[0],
        "ngff_axes": axes,
        "ngff_coordinate_transformations": transformations,
        "peak_rss_bytes": peak_rss,
        "peak_rss_method": "resource.getrusage(RUSAGE_SELF).ru_maxrss high-water mark",
        "mean_spectrum_sha256": sha256_array(means),
        "logical_sha256": logical_hash.hexdigest() if logical_hash is not None else None,
        "shape": list(shape),
        "dtype": str(array.dtype),
        "logical_bytes": int(array.nbytes),
        "band_block": band_block,
    }
    return result


def run_geo_out_of_core() -> dict[str, Any]:
    command = [sys.executable, str(Path(__file__).resolve()), "--geo-worker"]

    def child(validate: bool) -> dict[str, Any]:
        args = command + (["--validate-hash"] if validate else [])
        completed = subprocess.run(args, check=True, capture_output=True, text=True)
        lines = [line for line in completed.stdout.splitlines() if line.strip()]
        return json.loads(lines[-1])

    validation = child(True)
    if validation["logical_sha256"] != EXPECTED_HASHES["Geo"]:
        raise AssertionError(
            f"Geo logical hash mismatch: {validation['logical_sha256']}"
        )
    runs = [child(False) for _ in range(GEO_TIMED_RUNS)]
    if len({item["mean_spectrum_sha256"] for item in runs + [validation]}) != 1:
        raise AssertionError("Geo mean-spectrum checksum changed across processes")
    _, level_paths, _, _ = ngff_layout(PYRAMIDS["Geo"])
    storage = whole_array_payload_stats(PYRAMIDS["Geo"] / level_paths[0])
    result = {
        "protocol": (
            "one untimed full-cube validation/warmup in a fresh process followed by "
            "three timed fresh-process runs; NGFF level-path discovery included"
        ),
        "validation": validation,
        "timed_runs": runs,
        "stored_payload_bytes": storage["payload_bytes"],
        "stored_chunk_files": storage["chunk_count"],
        "system_ram_bytes": 25_769_803_776,
        "logical_cube_exceeds_ram": validation["logical_bytes"] > 25_769_803_776,
    }
    json_dump(GEO_RESULTS_PATH, result)
    return result


def write_rows(rows: list[dict[str, Any]]) -> None:
    fields = [
        "experiment",
        "dataset",
        "task",
        "condition",
        "block",
        "elapsed_s",
        "output_sha256",
        "payload_bytes",
        "chunk_count",
        "output_shape",
        "notes",
    ]
    with RAW_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geo-worker", action="store_true")
    parser.add_argument("--validate-hash", action="store_true")
    parser.add_argument("--skip-geo", action="store_true")
    parser.add_argument("--geo-only", action="store_true")
    args = parser.parse_args()
    logging.getLogger("ome_zarr").setLevel(logging.ERROR)

    if args.geo_worker:
        print(json.dumps(geo_worker(args.validate_hash)))
        return
    if args.geo_only:
        print("Benchmarking Geo full-cube out-of-core mean spectrum...", flush=True)
        run_geo_out_of_core()
        if PROTOCOL_PATH.exists():
            protocol = json.loads(PROTOCOL_PATH.read_text())
            protocol["geo_out_of_core_completed"] = True
            json_dump(PROTOCOL_PATH, protocol)
        print(f"Wrote {GEO_RESULTS_PATH}")
        return
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Run ome_advantage_prepare.py before benchmarking: {MANIFEST_PATH}"
        )

    rows: list[dict[str, Any]] = []
    print("Benchmarking matched metadata discovery (500 paired blocks)...", flush=True)
    benchmark_metadata(rows)
    print("Benchmarking exact stored versus on-demand multiscale access (30 blocks)...", flush=True)
    multiscale_details = benchmark_multiscale(rows)
    print("Benchmarking genuine OME-NGFF Beef chunk wrappers (30 blocks)...", flush=True)
    beef_details = benchmark_beef_chunks(rows)
    write_rows(rows)

    geo_result = None
    if not args.skip_geo:
        print("Benchmarking Geo full-cube out-of-core mean spectrum...", flush=True)
        geo_result = run_geo_out_of_core()

    protocol = {
        "scope": "local filesystem; immediately warmed selection for I/O; no WAN/cloud claim",
        "seed": SEED,
        "metadata_blocks": METADATA_BLOCKS,
        "io_blocks": IO_BLOCKS,
        "geo_timed_fresh_process_runs": GEO_TIMED_RUNS,
        "randomization": "condition order shuffled independently inside each paired block",
        "warm_policy": (
            "each timed multiscale and chunk-layout read was preceded immediately by "
            "the identical untimed selection"
        ),
        "materialization": "dense NumPy output; output SHA-256 computed after timing",
        "multiscale": multiscale_details,
        "beef_chunk_ablation": beef_details,
        "geo_out_of_core_completed": geo_result is not None,
        "bootstrap_resamples_planned": 10_000,
        "interpretation": {
            "ome_specific": "standardized semantic discovery of axes, levels, and transforms",
            "zarr_specific": "chunk/codec-dependent selective array access",
            "pyramid_specific": (
                "reduced intersected compressed payload from the complete stored-level "
                "configuration, including its level-specific chunks"
            ),
            "unmeasured": [
                "WAN/cloud latency",
                "GUI paint and interaction latency",
                "independent-reader interoperability",
                "cold-cache behavior",
                "full conversion wall time and peak memory",
            ],
        },
    }
    json_dump(PROTOCOL_PATH, protocol)
    print(f"Wrote {RAW_PATH} ({len(rows)} rows)")
    print(f"Wrote {PROTOCOL_PATH}")
    if geo_result is not None:
        print(f"Wrote {GEO_RESULTS_PATH}")


if __name__ == "__main__":
    main()
