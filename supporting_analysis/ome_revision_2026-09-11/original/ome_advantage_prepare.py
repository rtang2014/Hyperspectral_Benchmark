#!/usr/bin/env python3
"""Prepare and audit the matched Zarr/OME-NGFF controls used by the manuscript.

The three historical Beef chunk variants are root Zarr v2 arrays.  This script
wraps each array in a minimal, genuine OME-NGFF 0.4 image group.  Chunk payloads
are hard-linked, so the plain-Zarr source and OME-NGFF child array are byte-for-
byte and inode-for-inode identical; only the small group metadata is added.

For each existing OME-NGFF 0.5/Zarr v3 pyramid, this script also constructs
plain single-scale, OME single-scale, and plain multiscale controls.  Array
metadata are copied and every compressed chunk is hard-linked to the original
OME pyramid.  Together with the original OME pyramid these are four matched
stores that separate scale count from the OME semantic layer.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any

import zarr
from ome_zarr.io import parse_url
from ome_zarr.reader import Reader


BASE_DIR = Path(__file__).resolve().parent
CONTROL_DIR = BASE_DIR / "ome_advantage_controls"
MANIFEST = BASE_DIR / "ome_advantage_store_manifest.json"
GENERATOR = "ome_advantage_prepare.py"
CONTROL_SCHEMA = 2

PLAIN_BEEF = {
    "full-spectrum tile": BASE_DIR / "Beef_canonical_chunked_spectral.ome.zarr",
    "balanced": BASE_DIR / "Beef_canonical_chunked_balanced.ome.zarr",
    "shallow-spectrum/large-spatial tile": BASE_DIR
    / "Beef_canonical_chunked_spatial.ome.zarr",
}

PYRAMIDS = {
    "Beef": BASE_DIR / "Beef_fixed.ome.zarr",
    "Canola": BASE_DIR / "canola.ome.zarr",
    "Geo": BASE_DIR / "Geo.ome.zarr",
}

EXPECTED = {
    "Beef": {
        "shape": (510, 638, 1514),
        "dtype": "float64",
        "sha256": "1d28e56c154fcd5f5dc1a81e0aacf9c4d228d7df574ae06521fa9b63f3a93b77",
    },
    "Canola": {
        "shape": (224, 493, 926),
        "dtype": "float64",
        "sha256": "695dfb23121407584b5d335c845c8f56e92ed72b804fd1e61243fbf69cc6171e",
    },
    "Geo": {
        "shape": (178, 1024, 30618),
        "dtype": "float64",
        "sha256": "44ad604090ba144eec17226986c011cca9a9d3e35677c79aaaf1343cf330c9aa",
    },
}


def json_dump(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def tree_stats(path: Path) -> dict[str, int]:
    files = [p for p in path.rglob("*") if p.is_file()]
    return {
        "bytes": sum(p.stat().st_size for p in files),
        "file_count": len(files),
    }


def ome_v04_attrs(name: str) -> dict[str, Any]:
    return {
        "multiscales": [
            {
                "version": "0.4",
                "name": name,
                "axes": [
                    {"name": "c", "type": "channel"},
                    {"name": "y", "type": "space"},
                    {"name": "x", "type": "space"},
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [1.0, 1.0, 1.0]}
                        ],
                    }
                ],
            }
        ]
    }


def wrapper_name(label: str) -> str:
    slug = (
        label.lower()
        .replace("/", "-")
        .replace(" ", "-")
        .replace("--", "-")
    )
    return f"Beef_{slug}.ome.zarr"


def create_wrapper(label: str, source: Path) -> tuple[Path, float]:
    """Create an additive OME wrapper without modifying source payloads."""
    target = CONTROL_DIR / wrapper_name(label)
    marker = target / ".generated-by-ome-advantage"
    if target.exists():
        if not marker.exists() or marker.read_text().strip() != GENERATOR:
            raise RuntimeError(f"Refusing to reuse unrecognized directory: {target}")
        return target, 0.0

    started = perf_counter()
    child = target / "0"
    child.mkdir(parents=True)
    for src in source.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(source)
        dst = child / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.name.startswith(".z"):
            dst.write_bytes(src.read_bytes())
        else:
            os.link(src, dst)

    (target / ".zgroup").write_text('{"zarr_format": 2}\n')
    json_dump(target / ".zattrs", ome_v04_attrs(f"Beef — {label}"))
    marker.write_text(GENERATOR + "\n")
    return target, perf_counter() - started


def verify_wrapper(label: str, source: Path, target: Path, creation_s: float) -> dict[str, Any]:
    source_array = zarr.open_array(source, mode="r")
    wrapped_array = zarr.open_array(target / "0", mode="r")
    if source_array.shape != wrapped_array.shape:
        raise AssertionError(f"Shape mismatch for {label}")
    if source_array.dtype != wrapped_array.dtype:
        raise AssertionError(f"Dtype mismatch for {label}")
    if source_array.chunks != wrapped_array.chunks:
        raise AssertionError(f"Chunk mismatch for {label}")

    source_chunks = sorted(
        p.relative_to(source) for p in source.rglob("*") if p.is_file() and not p.name.startswith(".z")
    )
    linked = 0
    for rel in source_chunks:
        src = source / rel
        dst = target / "0" / rel
        if not dst.exists() or src.stat().st_ino != dst.stat().st_ino:
            raise AssertionError(f"Payload is not hard-linked: {rel}")
        linked += 1

    location = parse_url(str(target), mode="r")
    if location is None:
        raise AssertionError(f"OME reader could not parse {target}")
    nodes = list(Reader(location)())
    if len(nodes) != 1 or len(nodes[0].data) != 1:
        raise AssertionError(f"OME reader did not discover one image level for {target}")
    node = nodes[0]
    axes = node.metadata.get("axes")
    if [axis.get("name") for axis in axes] != ["c", "y", "x"]:
        raise AssertionError(f"Unexpected axes for {target}: {axes}")

    child_stats = tree_stats(target / "0")
    ome_metadata_bytes = (target / ".zgroup").stat().st_size + (target / ".zattrs").stat().st_size
    auxiliary_bytes = (target / ".generated-by-ome-advantage").stat().st_size
    copied_child_metadata_bytes = sum(
        path.stat().st_size
        for path in (target / "0").rglob("*")
        if path.is_file() and path.name.startswith(".z")
    )
    return {
        "label": label,
        "plain_zarr_source": str(source),
        "ome_ngff_wrapper": str(target),
        "ome_ngff_version": "0.4",
        "zarr_format": 2,
        "shape": list(source_array.shape),
        "dtype": str(source_array.dtype),
        "chunks": list(source_array.chunks),
        "codec": "Blosc/Zstd level 5 with byte shuffle",
        "payload_chunk_files": linked,
        "all_payload_inodes_identical": True,
        "child_array_bytes": child_stats["bytes"],
        "ome_group_metadata_bytes": ome_metadata_bytes,
        "copied_child_array_metadata_bytes": copied_child_metadata_bytes,
        "wrapper_auxiliary_bytes": auxiliary_bytes,
        "wrapper_total_new_bytes": (
            ome_metadata_bytes + copied_child_metadata_bytes + auxiliary_bytes
        ),
        "wrapper_creation_seconds": creation_s,
        "ome_discovered_axes": [axis["name"] for axis in axes],
        "ome_discovered_levels": len(node.data),
        "canonical_sha256": EXPECTED["Beef"]["sha256"],
        "exact_equivalence_basis": (
            "Every non-metadata file is the same hard-linked inode as the already "
            "SHA-256-validated plain Zarr source."
        ),
    }


def v3_control_name(dataset: str, scale_scope: str, include_ome: bool) -> str:
    semantic = "ome" if include_ome else "plain"
    suffix = ".ome.zarr" if include_ome else ".zarr"
    return f"{dataset}_{semantic}_{scale_scope}{suffix}"


def v3_control_marker(target: Path) -> Path:
    """Return a sidecar marker path that is not visible inside the Zarr store."""
    return CONTROL_DIR / f".{target.name}.generated.json"


def source_ngff(path: Path) -> tuple[dict[str, Any], list[str]]:
    root = zarr.open_group(path, mode="r")
    attrs = dict(root.attrs)
    ome = attrs.get("ome")
    if not isinstance(ome, dict) or ome.get("version") != "0.5":
        raise AssertionError(f"{path} is not an OME-NGFF 0.5 group")
    paths = [str(item["path"]) for item in ome["multiscales"][0]["datasets"]]
    if len(paths) != 5:
        raise AssertionError(f"Expected five levels in {path}, found {paths}")
    return attrs, paths


def create_v3_control(
    dataset: str,
    source: Path,
    scale_scope: str,
    include_ome: bool,
) -> tuple[Path, float]:
    """Create a matched Zarr v3 group whose chunks are hard-linked to source."""
    if scale_scope not in {"single-scale", "pyramid"}:
        raise ValueError(scale_scope)
    source_attrs, source_paths = source_ngff(source)
    level_paths = source_paths[:1] if scale_scope == "single-scale" else source_paths
    target = CONTROL_DIR / v3_control_name(dataset, scale_scope, include_ome)
    marker = v3_control_marker(target)
    marker_payload = {
        "generator": GENERATOR,
        "schema": CONTROL_SCHEMA,
        "dataset": dataset,
        "source": str(source),
        "scale_scope": scale_scope,
        "include_ome": include_ome,
        "level_paths": level_paths,
    }
    if target.exists():
        if not marker.exists() or json.loads(marker.read_text()) != marker_payload:
            raise RuntimeError(f"Refusing to reuse unrecognized directory: {target}")
        return target, 0.0

    started = perf_counter()
    target.mkdir(parents=True)
    attrs = deepcopy(source_attrs)
    if include_ome:
        attrs["ome"]["multiscales"][0]["datasets"] = attrs["ome"]["multiscales"][0][
            "datasets"
        ][: len(level_paths)]
    else:
        attrs.pop("ome", None)
    json_dump(
        target / "zarr.json",
        {
            "attributes": attrs,
            "zarr_format": 3,
            "node_type": "group",
        },
    )

    for level_path in level_paths:
        source_level = source / level_path
        target_level = target / level_path
        target_level.mkdir(parents=True)
        for src in source_level.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(source_level)
            dst = target_level / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.name == "zarr.json":
                dst.write_bytes(src.read_bytes())
            else:
                os.link(src, dst)
    json_dump(marker, marker_payload)
    return target, perf_counter() - started


def verify_v3_control(
    dataset: str,
    source: Path,
    target: Path,
    scale_scope: str,
    include_ome: bool,
    creation_s: float,
) -> dict[str, Any]:
    source_attrs, source_paths = source_ngff(source)
    expected_paths = source_paths[:1] if scale_scope == "single-scale" else source_paths
    root = zarr.open_group(target, mode="r")
    target_paths = sorted(
        root.array_keys(), key=lambda item: int(item) if item.isdigit() else item
    )
    if target_paths != expected_paths:
        raise AssertionError(f"Unexpected arrays in {target}: {target_paths}")
    if ("ome" in dict(root.attrs)) != include_ome:
        raise AssertionError(f"OME attribute mismatch in {target}")

    linked_chunks = 0
    copied_array_metadata_bytes = 0
    for level_path in expected_paths:
        source_array = zarr.open_array(source / level_path, mode="r")
        target_array = zarr.open_array(target / level_path, mode="r")
        if (
            source_array.shape != target_array.shape
            or source_array.dtype != target_array.dtype
            or source_array.chunks != target_array.chunks
        ):
            raise AssertionError(f"Array metadata mismatch: {target / level_path}")
        copied_array_metadata_bytes += (target / level_path / "zarr.json").stat().st_size
        for src in (source / level_path).rglob("*"):
            if not src.is_file() or src.name == "zarr.json":
                continue
            dst = target / level_path / src.relative_to(source / level_path)
            if not dst.exists() or src.stat().st_ino != dst.stat().st_ino:
                raise AssertionError(f"Payload is not hard-linked: {dst}")
            linked_chunks += 1

    if include_ome:
        location = parse_url(str(target), mode="r")
        nodes = list(Reader(location)()) if location is not None else []
        if len(nodes) != 1 or len(nodes[0].data) != len(expected_paths):
            raise AssertionError(f"OME semantic discovery failed for {target}")

    root_metadata_bytes = (target / "zarr.json").stat().st_size
    return {
        "dataset": dataset,
        "scale_scope": scale_scope,
        "semantic_layer": "OME-NGFF 0.5" if include_ome else "plain Zarr",
        "path": str(target),
        "source_ome_pyramid": str(source),
        "level_paths": expected_paths,
        "zarr_format": 3,
        "all_chunk_inodes_identical_to_source": True,
        "hard_linked_chunk_files": linked_chunks,
        "root_metadata_bytes": root_metadata_bytes,
        "copied_array_metadata_bytes": copied_array_metadata_bytes,
        "new_metadata_bytes": root_metadata_bytes + copied_array_metadata_bytes,
        "creation_seconds": creation_s,
        "retained_non_ome_root_attributes": sorted(
            key for key in source_attrs if key != "ome"
        ),
    }


def audit_pyramid(dataset: str, path: Path, plain_pyramid: Path) -> dict[str, Any]:
    root = zarr.open_group(path, mode="r")
    attrs = dict(root.attrs)
    ome = attrs.get("ome")
    if not isinstance(ome, dict) or ome.get("version") != "0.5":
        raise AssertionError(f"{path} is not OME-NGFF 0.5")
    datasets = ome["multiscales"][0]["datasets"]
    level_paths = [str(item["path"]) for item in datasets]
    arrays = [root[level] for level in level_paths]
    expected = EXPECTED[dataset]
    if tuple(arrays[0].shape) != expected["shape"] or str(arrays[0].dtype) != expected["dtype"]:
        raise AssertionError(f"Unexpected base array for {dataset}")

    location = parse_url(str(path), mode="r")
    nodes = list(Reader(location)()) if location is not None else []
    if len(nodes) != 1 or len(nodes[0].data) != len(arrays):
        raise AssertionError(f"OME semantic discovery failed for {dataset}")
    node = nodes[0]
    axes = node.metadata.get("axes", [])
    transforms = node.metadata.get("coordinateTransformations", [])
    if [axis.get("name") for axis in axes] != ["c", "y", "x"]:
        raise AssertionError(f"Unexpected axes for {dataset}")

    total = tree_stats(path)
    base = tree_stats(path / level_paths[0])
    root_metadata = path / "zarr.json"
    return {
        "dataset": dataset,
        "path": str(path),
        "ome_ngff_version": "0.5",
        "zarr_format": 3,
        "level_paths": level_paths,
        "level_shapes": [list(a.shape) for a in arrays],
        "level_chunks": [list(a.chunks) for a in arrays],
        "dtype": str(arrays[0].dtype),
        "axes": axes,
        "coordinate_transformations": transforms,
        "semantic_discovery_pass": True,
        "direct_zarr_control": str(path / level_paths[0]),
        "plain_pyramid_control": str(plain_pyramid),
        "pixel_payload_identity": (
            "Every plain-control chunk is hard-linked to the corresponding OME-pyramid chunk."
        ),
        "canonical_sha256": expected["sha256"],
        "logical_level0_bytes": int(arrays[0].nbytes),
        "base_stored_bytes": base["bytes"],
        "total_stored_bytes": total["bytes"],
        "pyramid_overhead_bytes": total["bytes"] - base["bytes"],
        "pyramid_overhead_percent_of_base": 100.0 * (total["bytes"] - base["bytes"]) / base["bytes"],
        "total_file_count": total["file_count"],
        "root_metadata_bytes": root_metadata.stat().st_size,
        "wavelength_metadata": (
            "absent"
            if "wavelength_nm" not in attrs
            else "custom root wavelength_nm attribute (not a standardized NGFF spectral coordinate)"
        ),
    }


def main() -> None:
    CONTROL_DIR.mkdir(exist_ok=True)
    wrappers = []
    for label, source in PLAIN_BEEF.items():
        target, creation_s = create_wrapper(label, source)
        wrappers.append(verify_wrapper(label, source, target, creation_s))

    matched_controls = []
    plain_pyramids: dict[str, Path] = {}
    for dataset, source in PYRAMIDS.items():
        records = []
        for scale_scope, include_ome in (
            ("single-scale", False),
            ("single-scale", True),
            ("pyramid", False),
        ):
            target, creation_s = create_v3_control(
                dataset, source, scale_scope, include_ome
            )
            record = verify_v3_control(
                dataset,
                source,
                target,
                scale_scope,
                include_ome,
                creation_s,
            )
            records.append(record)
            if scale_scope == "pyramid" and not include_ome:
                plain_pyramids[dataset] = target
        original_root_bytes = (source / "zarr.json").stat().st_size
        plain_root_bytes = next(
            record["root_metadata_bytes"]
            for record in records
            if record["scale_scope"] == "pyramid"
            and record["semantic_layer"] == "plain Zarr"
        )
        matched_controls.append(
            {
                "dataset": dataset,
                "controls": records,
                "ome_pyramid": str(source),
                "ome_pyramid_root_metadata_bytes": original_root_bytes,
                "plain_pyramid_root_metadata_bytes": plain_root_bytes,
                "ome_attribute_disk_increment_bytes": original_root_bytes
                - plain_root_bytes,
                "comparison_basis": (
                    "All child-array metadata bytes are copied and all compressed chunks "
                    "are hard-linked; OME-versus-plain pyramid roots differ only by the "
                    "OME attribute."
                ),
            }
        )

    pyramids = [
        audit_pyramid(dataset, path, plain_pyramids[dataset])
        for dataset, path in PYRAMIDS.items()
    ]
    payload = {
        "purpose": "Matched component controls for OME-NGFF-specific benchmarking",
        "generated_by": GENERATOR,
        "beef_ome_wrappers": wrappers,
        "matched_v3_controls": matched_controls,
        "ome_ngff_pyramids": pyramids,
        "interpretation_boundary": {
            "chunking_and_compression": "Zarr array-layer properties",
            "multiscale_speed": (
                "complete stored-level configuration property (reduced resolution plus "
                "level-specific chunks), with paths exposed by OME-NGFF"
            ),
            "ome_specific": "standardized axes, level paths, and coordinate-transform discovery",
            "not_tested": [
                "WAN or cloud object storage",
                "independent-reader interoperability",
                "standardized hyperspectral wavelength coordinates",
                "GUI display latency",
            ],
        },
    }
    json_dump(MANIFEST, payload)
    print(f"Wrote {MANIFEST}")
    for item in wrappers:
        print(
            f"{item['label']}: chunks={tuple(item['chunks'])}, "
            f"payload_files={item['payload_chunk_files']}, OME/Zarr group metadata={item['ome_group_metadata_bytes']} B"
        )
    for item in matched_controls:
        print(
            f"{item['dataset']}: four matched Zarr/OME scale configurations; "
            f"OME root increment={item['ome_attribute_disk_increment_bytes']} B"
        )
    for item in pyramids:
        print(
            f"{item['dataset']}: {len(item['level_paths'])} levels, "
            f"pyramid overhead={item['pyramid_overhead_percent_of_base']:.2f}%"
        )


if __name__ == "__main__":
    main()
