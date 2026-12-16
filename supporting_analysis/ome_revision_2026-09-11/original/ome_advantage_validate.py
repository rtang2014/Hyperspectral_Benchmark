#!/usr/bin/env python3
"""Stream and verify logical level-0 hashes for the three OME-NGFF pyramids."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import zarr


BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR / "ome_advantage_exact_verification.json"
STORES = {
    "Beef": BASE_DIR / "Beef_fixed.ome.zarr",
    "Canola": BASE_DIR / "canola.ome.zarr",
    "Geo": BASE_DIR / "Geo.ome.zarr",
}
EXPECTED = {
    "Beef": "1d28e56c154fcd5f5dc1a81e0aacf9c4d228d7df574ae06521fa9b63f3a93b77",
    "Canola": "695dfb23121407584b5d335c845c8f56e92ed72b804fd1e61243fbf69cc6171e",
    "Geo": "44ad604090ba144eec17226986c011cca9a9d3e35677c79aaaf1343cf330c9aa",
}

VERIFICATION_BASIS = {
    "Beef": "cross-representation equivalence to the canonical NumPy array",
    "Canola": "cross-representation equivalence to the canonical NumPy array",
    "Geo": (
        "integrity check against the recorded expected hash; exact source granule and "
        "an independent second representation remain unresolved"
    ),
}


def ngff_level0(path: Path) -> tuple[str, object]:
    root = zarr.open_group(path, mode="r")
    attrs = dict(root.attrs)
    ome = attrs.get("ome")
    if not isinstance(ome, dict):
        raise AssertionError(f"OME metadata missing from {path}")
    datasets = ome["multiscales"][0]["datasets"]
    level0_path = str(datasets[0]["path"])
    return level0_path, root[level0_path]


def verify(dataset: str, path: Path) -> dict[str, object]:
    level0_path, array = ngff_level0(path)
    digest = hashlib.sha256()
    started = perf_counter()
    band_block = int(array.chunks[0])
    for b0 in range(0, int(array.shape[0]), band_block):
        b1 = min(int(array.shape[0]), b0 + band_block)
        block = np.ascontiguousarray(array[b0:b1, :, :])
        digest.update(memoryview(block).cast("B"))
        del block
    elapsed = perf_counter() - started
    observed = digest.hexdigest()
    expected = EXPECTED[dataset]
    return {
        "dataset": dataset,
        "path": str(path),
        "array_path_discovered_from_ngff": level0_path,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "chunks": list(array.chunks),
        "logical_bytes": int(array.nbytes),
        "streaming_band_block": band_block,
        "logical_c_order_sha256": observed,
        "expected_sha256": expected,
        "sha256_match": observed == expected,
        "verification_basis": VERIFICATION_BASIS[dataset],
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    records = [verify(dataset, path) for dataset, path in STORES.items()]
    if not all(record["sha256_match"] for record in records):
        raise AssertionError(records)
    payload = {
        "method": (
            "level 0 streamed in spectral-chunk-depth blocks; each dense C-order "
            "block appended to SHA-256 in increasing spectral order; the level-0 path "
            "was discovered from OME-NGFF metadata"
        ),
        "scope_note": (
            "Beef and Canola hashes support prior cross-representation equivalence. "
            "Geo supports recorded-store integrity only because its exact source granule "
            "and an independent comparison representation are not documented."
        ),
        "records": records,
        "all_pass": True,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {OUTPUT}")
    for record in records:
        print(
            f"{record['dataset']}: {record['logical_c_order_sha256']} "
            f"({record['elapsed_seconds']:.2f} s)"
        )


if __name__ == "__main__":
    main()
