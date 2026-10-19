# OME-Zarr hyperspectral benchmarks — latest code

Minimal code release for the 17 October 2026 analysis. Only one current version
of each required program is included. No historical programs, manuscripts,
manuscript-generation code, figures, large datasets, or recorded result bundles.

## Programs

- `benchmark_revision.py`: 30-block paired Beef chunk-geometry benchmark,
  10,000-resample bootstrap intervals, full-array float32 precision audit,
  and timing-summary recomputation.
- `http_control.py`: instrumented loopback HTTP comparison, 30 paired blocks,
  fresh versus persistent client state, output hashes and request/byte traces.
- `selection_benchmark.py`: required shared helper for exact coordinate maps,
  selections, NGFF discovery, hash checks, and environment capture. Also supports
  a standalone multiscale benchmark and synthetic coordinate-mapping validation.
  This helper is a dependency, not an alternative version of the main program.

## Install and validate

Use Python 3.12 in a dedicated environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python selection_benchmark.py --mode validate
```

The synthetic validation needs no empirical images. Installation into a new
environment has not been independently tested; the code was checked using the
configured research environment. The full data-dependent benchmarks are not
rerun merely to package this code.

## Data and running

Set `OME_BENCH_DATA` to a local benchmark input folder, or put inputs in `data/`:

```text
data/
  Beef_fixed.ome.zarr/
  canola.ome.zarr/
  Geo.ome.zarr/
  Beef_canonical.npy
  ome_advantage_store_manifest.json
  ome_advantage_controls/
```

The chunk experiment needs the manifest and its three Beef OME-NGFF layout
wrappers beneath `ome_advantage_controls/`, including their complete chunk
payloads. The precision and HTTP experiments need only the three original OME
pyramids. The previously collected raw-data sharing folder has dataset-specific
subfolders and does not include the generated control wrappers; it is not a
drop-in benchmark input folder. Supply the appropriate complete stores rather
than treating raw and processed representations as interchangeable.

```sh
export OME_BENCH_DATA="/absolute/path/to/benchmark_inputs"
export OME_BENCH_OUTPUT="$PWD/results/run_01"
python benchmark_revision.py chunks
python benchmark_revision.py precision
python http_control.py
python benchmark_revision.py summarize
```

Use a new output directory for each new run. `chunks`, `precision`, and the HTTP
program refuse existing respective result subdirectories. `summarize` recomputes
summary files from the chunk timing CSV in the selected output folder. Without
`OME_BENCH_OUTPUT`, results go to `results/` beside the programs.

## Scope

Local warm-cache measurements and loopback HTTP are not cold-cache, cloud object
store, or WAN performance measurements. Fresh HTTP client state does not evict
the server filesystem cache. Repeated blocks are technical repetitions on one
machine, not independent specimens. Precision errors do not establish downstream
scientific equivalence. No missing measurements or results are invented.

The experimental calculations are retained from the latest revision; imports
and default paths were simplified for this flat repository. Recorded historical
source hashes will therefore differ from these packaged files.

Upload these six files as the GitHub repository contents. Share the large data
and figure collections separately. No upload was performed, and no license was
selected on the authors' behalf; choose a license and confirm authorship and
redistribution rights before public release.
