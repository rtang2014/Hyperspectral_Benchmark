# Choosing OME-Zarr storage settings for hyperspectral imaging

This repository accompanies *Choosing OME-Zarr Storage Settings for Planned Hyperspectral Imaging Tasks*. The optimizer takes an image, expected task frequencies, and storage and memory budgets. It recommends chunk dimensions and stored resolutions by estimating the total time to prepare the image and perform the planned tasks.

## Run a recommendation

Use Python 3.12 on macOS or Linux. From the repository root, run the following commands in a shell.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python current_study/recommend.py --input current_study/inputs/IndianPine.npy --profile mixed --horizon 10000 --storage-bytes 16147200 --memory-bytes 536870912 --output recommendation-local.json
```

For the included 64-band Indian Pine image, the expected recommendation is `c5_d4`. Each chunk groups 32 channels and 64 × 64 pixels. The store contains the original resolution and four smaller resolutions. The command writes its ranking to a new JSON file. Choose a fresh output filename for another run. The example uses the original selector for viewing, wavelength access, spectral extraction, and spectral angle mapping. Whole-image principal component analysis (PCA) enters the separate five-task experiment.

## Reproduce the published comparisons

Run the checks below from the repository root. Use a fresh working copy for each replay because the analysis programs write their summaries into their study directories.

| Study | Command | Expected observation |
|---|---|---|
| Original selector | `python current_study/verify_release.py` | Checks the 16,200 recorded outputs, fitted coefficients, and 72 selected scenarios. Run this first to verify the release checksums. |
| Five-task Indian Pine comparison | `python five_task/evaluate.py` | Both models choose `c5_d4` with one or 25 PCA runs per 100 operations. Results are written to `five_task/results.json`. The coefficient-fit replay is timed again, so overhead varies slightly. |
| Full 510-band Beef transfer | `python beef_transfer/summarize.py` | Recreates `beef_transfer/results.json` from all 84 observations, using only the Python standard library. At the installed 24 GiB the model returned no recommendation. At a 40 GiB planning limit it chose the 64-channel setting, with measured workload totals of 59.7 and 629.9 seconds. |

The replays use recorded measurements. To collect new timings, use a separate working copy. For Indian Pine, run `python five_task/rebuild_stores.py` and then `python five_task/experiment.py`. For the full Beef transfer on macOS, set `BEEF_ARRAY` to the path of the matching processed float64 NumPy cube and run `python beef_transfer/transfer.py`. Its input file SHA-256 is `4c4ef17f0531bc2e47d0bbade0c2ad0e4f60b1d8e1b440122a4d8d33a2c7ba87`. Construction requires fresh store directories. Timing and memory use depend on the machine.

## Code and data

- `current_study/` contains the original selector, fitted model, protocols, and validation records.
- `pca/` contains image preparation and whole-image PCA benchmark, reporting, and numerical validation code.
- `five_task/` and `beef_transfer/` contain the PCA-inclusive optimizer evaluations.
- `revision_analyses/` contains the preparation-cost, timing-model, and memory sensitivity analyses.
- `supporting_analysis/` contains the component benchmarks, metadata and numerical checks, and scientific figure code. Their experiment directories retain the identifiers used in the evidence packages. Several require the corresponding supplementary records or external study inputs. Additional analysis dependencies are in `supporting_analysis/requirements.txt`.
- `Code_inventory.csv` gives the provenance and SHA-256 of each retained script. Two experiment drivers use repository-relative module paths. The source and repository hashes identify those changes.

The bundled Indian Pine array is a 64-band derivative of the CC0 Purdue acquisition. Attribution is included in `current_study/inputs/SOURCE_CITATION.txt`. The Beef, Canola, and Geo image arrays are separate research inputs. Their provenance and availability are described in the manuscript and supplementary files. [Indian Pine source record](https://doi.org/10.4231/R7RX991C)
