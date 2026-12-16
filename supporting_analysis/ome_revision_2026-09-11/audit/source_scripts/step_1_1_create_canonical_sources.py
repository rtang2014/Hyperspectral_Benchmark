#!/usr/bin/env python3
"""
Phase 1, Step 1.1: Create Canonical Data Sources

Converts Beef (and Geo, Canola) from ONE source (MATLAB compressed) to canonical float64
in all target formats:
  - .npy (float64)
  - .mat (float64 uncompressed)
  - .hdr/.raw (float64 ENVI)
  - .ome.zarr (float64, single-scale base + 4-level pyramid)

Then compute SHA256 hashes for verification.
"""
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Optional, Tuple, Dict, Any

import numpy as np
import scipy.io
import zarr
from ome_zarr.io import parse_url
from ome_zarr.writer import write_image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
DATASETS = {
    "Beef": {
        "mat_compressed": BASE_DIR / "Beef.mat",
        "cube_var": "Image",
        "wave_var": "Wavelength",
    },
    "Geo": {
        "mat_compressed": BASE_DIR / "Geo.ome.zarr",  # Placeholder; check actual file
        "cube_var": "Image",
        "wave_var": "Wavelength",
    },
    "Canola": {
        "mat_compressed": BASE_DIR / "canola.mat",
        "cube_var": "Image",
        "wave_var": "Wavelength",
    },
}


def orient_cube(
    cube: np.ndarray,
    wavelength: Optional[np.ndarray] = None,
    spectral_axis: Optional[int] = None,
    band_count_hint: Optional[int] = None,
) -> np.ndarray:
    """Ensure cube is (bands, lines, samples) = (spectral, y, x)."""
    if spectral_axis is not None:
        if spectral_axis == 1:
            cube = np.moveaxis(cube, 1, 0)
        elif spectral_axis == 2:
            cube = np.moveaxis(cube, 2, 0)
    elif band_count_hint is not None:
        # Find which axis has band_count_hint size
        if cube.shape[0] == band_count_hint:
            pass  # Already correct
        elif cube.shape[1] == band_count_hint:
            cube = np.moveaxis(cube, 1, 0)
        elif cube.shape[2] == band_count_hint:
            cube = np.moveaxis(cube, 2, 0)
    return cube


def load_mat_cube(
    mat_file: str,
    cube_var: str,
    wave_var: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load MATLAB cube (compressed or uncompressed), return as float64."""
    try:
        mat = scipy.io.loadmat(mat_file)
        wavelength = np.asarray(mat[wave_var]).flatten() if wave_var else None
        cube = orient_cube(np.asarray(mat[cube_var]), wavelength=wavelength)
    except NotImplementedError as exc:
        if "matlab v7.3" not in str(exc).lower():
            raise
        import h5py
        with h5py.File(mat_file, "r") as h:
            wavelength = (
                np.asarray(h[wave_var]).flatten() if wave_var else None
            )
            cube = orient_cube(np.asarray(h[cube_var]), wavelength=wavelength)
    
    # Ensure float64
    cube = cube.astype(np.float64, copy=False)
    return cube, wavelength


def compute_sha256(data: np.ndarray) -> str:
    """Compute SHA256 hash of array data."""
    hasher = hashlib.sha256()
    hasher.update(data.tobytes())
    return hasher.hexdigest()


def create_canonical_npy(cube: np.ndarray, name: str) -> Dict[str, Any]:
    """Save canonical float64 as .npy file."""
    out_path = BASE_DIR / f"{name}_canonical.npy"
    logger.info(f"Creating {out_path.name}")
    
    start = perf_counter()
    np.save(out_path, cube)
    elapsed = perf_counter() - start
    
    size = out_path.stat().st_size
    sha256 = compute_sha256(cube)
    
    logger.info(f"  Shape: {cube.shape}, dtype: {cube.dtype}, size: {size/1e6:.1f} MiB")
    logger.info(f"  SHA256: {sha256} (wrote in {elapsed:.2f}s)")
    
    return {
        "format": "npy",
        "path": str(out_path),
        "shape": cube.shape,
        "dtype": str(cube.dtype),
        "size_bytes": size,
        "sha256": sha256,
        "write_time_s": elapsed,
    }


def create_canonical_mat(cube: np.ndarray, wavelength: Optional[np.ndarray], name: str) -> Dict[str, Any]:
    """Save canonical float64 as uncompressed MATLAB .mat file."""
    out_path = BASE_DIR / f"{name}_canonical.mat"
    logger.info(f"Creating {out_path.name}")
    
    mat_dict = {"Image": cube}
    if wavelength is not None:
        mat_dict["Wavelength"] = wavelength
    
    start = perf_counter()
    scipy.io.savemat(out_path, mat_dict, do_compression=False)
    elapsed = perf_counter() - start
    
    size = out_path.stat().st_size
    sha256 = compute_sha256(cube)
    
    logger.info(f"  Shape: {cube.shape}, dtype: {cube.dtype}, size: {size/1e6:.1f} MiB")
    logger.info(f"  SHA256: {sha256} (wrote in {elapsed:.2f}s)")
    
    return {
        "format": "mat_uncompressed",
        "path": str(out_path),
        "shape": cube.shape,
        "dtype": str(cube.dtype),
        "size_bytes": size,
        "sha256": sha256,
        "write_time_s": elapsed,
    }


def create_canonical_envi(cube: np.ndarray, wavelength: Optional[np.ndarray], name: str) -> Dict[str, Any]:
    """Save canonical float64 as ENVI .hdr + .raw files."""
    hdr_path = BASE_DIR / f"{name}_canonical.hdr"
    dat_path = BASE_DIR / f"{name}_canonical.raw"
    
    logger.info(f"Creating {hdr_path.name} + {dat_path.name}")
    
    # Write raw data
    start = perf_counter()
    # Pixel interleave: for every (line, sample), store all bands contiguously.
    cube_for_write = np.ascontiguousarray(np.transpose(cube, (1, 2, 0)))  # (lines, samples, bands)
    with open(dat_path, "wb") as f:
        f.write(cube_for_write.tobytes())
    elapsed = perf_counter() - start
    
    dat_size = dat_path.stat().st_size
    
    # Write ENVI header
    lines, samples, bands = cube_for_write.shape
    hdr_content = f"""ENVI
description = {{Canonical {name} dataset (float64)}}
samples = {samples}
lines = {lines}
bands = {bands}
header offset = 0
file type = ENVI Standard
data type = 5
interleave = bip
byte order = 0
"""
    if wavelength is not None:
        wl_list = ", ".join(f"{w:.4f}" for w in wavelength)
        hdr_content += f"wavelength = {{{wl_list}}}\n"
    
    hdr_path.write_text(hdr_content)
    
    sha256 = compute_sha256(cube)
    logger.info(f"  Shape: {cube.shape}, dtype: {cube.dtype}, .raw size: {dat_size/1e6:.1f} MiB")
    logger.info(f"  SHA256: {sha256} (wrote in {elapsed:.2f}s)")
    
    return {
        "format": "envi",
        "path_hdr": str(hdr_path),
        "path_dat": str(dat_path),
        "shape": cube.shape,
        "dtype": str(cube.dtype),
        "size_bytes": dat_size,
        "sha256": sha256,
        "write_time_s": elapsed,
    }


def create_canonical_ome_zarr(cube: np.ndarray, wavelength: Optional[np.ndarray], name: str) -> Dict[str, Any]:
    """
    Save canonical float64 as OME-Zarr with 1 base + 4 pyramid levels.
    Store metadata about chunk configs for later testing.
    """
    out_path = BASE_DIR / f"{name}_canonical.ome.zarr"
    logger.info(f"Creating {out_path.name}")
    
    # Remove if exists
    if out_path.exists():
        import shutil
        shutil.rmtree(out_path)
    
    start = perf_counter()
    
    # Use balanced chunk config: (bands, 128, 128)
    chunks = (cube.shape[0], 128, 128)
    
    store = parse_url(str(out_path), mode="w").store
    root = zarr.open_group(store=store, mode="w")
    
    # Use Scaler object properly
    from ome_zarr.scale import Scaler
    scaler = Scaler(downscale=2, method="mean")
    
    write_image(
        image=cube,
        group=root,
        axes="zyx",
        storage_options={"chunks": chunks},
        scaler=scaler,
    )
    
    elapsed = perf_counter() - start
    
    # Calculate total size (base + pyramid)
    total_size = sum(
        f.stat().st_size
        for f in out_path.rglob("*")
        if f.is_file()
    )
    
    # Get base resolution info
    base_group = zarr.open_group(store=store, mode="r")
    base_array = base_group["0"]
    
    sha256 = compute_sha256(cube)
    logger.info(f"  Shape: {cube.shape}, dtype: {cube.dtype}, chunks: {chunks}")
    logger.info(f"  Base array shape: {base_array.shape}")
    logger.info(f"  Total size (base + 4 pyramid levels): {total_size/1e6:.1f} MiB")
    logger.info(f"  SHA256: {sha256} (wrote in {elapsed:.2f}s)")
    
    return {
        "format": "ome_zarr",
        "path": str(out_path),
        "shape": cube.shape,
        "dtype": str(cube.dtype),
        "chunks": chunks,
        "pyramid_levels": 5,
        "size_bytes": total_size,
        "sha256": sha256,
        "write_time_s": elapsed,
    }


def main():
    logger.info("=" * 80)
    logger.info("Phase 1, Step 1.1: Creating Canonical Data Sources")
    logger.info("=" * 80)
    
    results = {}
    
    # Process Beef (can add Geo and Canola later)
    for dataset_name in ["Beef"]:
        logger.info(f"\nProcessing {dataset_name}...")
        
        meta = DATASETS[dataset_name]
        mat_path = meta["mat_compressed"]
        
        if not mat_path.exists():
            logger.warning(f"  Skipping {dataset_name}: {mat_path} not found")
            continue
        
        logger.info(f"  Loading from {mat_path.name}")
        cube, wavelength = load_mat_cube(
            str(mat_path),
            meta["cube_var"],
            meta["wave_var"],
        )
        
        logger.info(f"  Loaded: shape={cube.shape}, dtype={cube.dtype}")
        
        results[dataset_name] = {
            "source_mat": str(mat_path),
            "canonical_formats": {},
        }
        
        # Create all canonical formats
        results[dataset_name]["canonical_formats"]["npy"] = create_canonical_npy(cube, dataset_name)
        results[dataset_name]["canonical_formats"]["mat"] = create_canonical_mat(cube, wavelength, dataset_name)
        results[dataset_name]["canonical_formats"]["envi"] = create_canonical_envi(cube, wavelength, dataset_name)
        
        # OME-Zarr will be created separately in step 1.1b
        logger.info("  (OME-Zarr will be created in a separate step)")
    
    # Save results metadata
    results_path = BASE_DIR / "canonical_sources_manifest.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults manifest saved to {results_path.name}")
    logger.info("\n" + "=" * 80)
    logger.info("Phase 1, Step 1.1: COMPLETE")
    logger.info("=" * 80)
    logger.info("\nNext: Run Phase 1, Step 1.2 (Equivalence Verification)")


if __name__ == "__main__":
    main()
