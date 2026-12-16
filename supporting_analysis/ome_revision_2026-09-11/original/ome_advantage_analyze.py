#!/usr/bin/env python3
"""Analyze OME-NGFF advantage benchmarks and generate publication artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "ome_advantage_raw_timings.csv"
STORE_PATH = BASE_DIR / "ome_advantage_store_manifest.json"
GEO_PATH = BASE_DIR / "ome_advantage_geo_out_of_core.json"
SUMMARY_PATH = BASE_DIR / "ome_advantage_summary.csv"
CONTRASTS_PATH = BASE_DIR / "ome_advantage_contrasts.json"
RESULTS_PATH = BASE_DIR / "OME_ADVANTAGE_RESULTS.md"

FIGURE_PATHS = {
    "design": BASE_DIR / "ome_advantage_figure_design.png",
    "metadata": BASE_DIR / "ome_advantage_figure_metadata.png",
    "multiscale": BASE_DIR / "ome_advantage_figure_multiscale.png",
    "chunks": BASE_DIR / "ome_advantage_figure_chunks.png",
    "out_of_core": BASE_DIR / "ome_advantage_figure_out_of_core.png",
}

BOOTSTRAPS = 10_000
COLORS = {
    "direct-known-array": "#4C78A8",
    "plain-pyramid-generic": "#B279A2",
    "ome-pyramid-generic": "#F58518",
    "ome-ngff-discovery": "#54A24B",
    "level0-on-demand": "#E45756",
    "stored-level4": "#4C78A8",
    "stored-level2": "#4C78A8",
    "full-spectrum tile": "#4C78A8",
    "balanced": "#F58518",
    "shallow-spectrum/large-spatial tile": "#54A24B",
}


def seeded_rng(label: str) -> np.random.Generator:
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
    return np.random.default_rng(seed)


def bootstrap_stat(values: np.ndarray, statistic: str, label: str) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = seeded_rng(label)
    samples = values[rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))]
    if statistic == "median":
        estimates = np.median(samples, axis=1)
    else:
        raise ValueError(statistic)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def paired_bootstrap(
    frame: pd.DataFrame,
    numerator: str,
    denominator: str,
    label: str,
) -> dict[str, float]:
    pivot = frame.pivot(index="block", columns="condition", values="elapsed_s")
    pivot = pivot[[numerator, denominator]].dropna()
    a = pivot[numerator].to_numpy(float)
    b = pivot[denominator].to_numpy(float)
    rng = seeded_rng(label)
    indices = rng.integers(0, len(pivot), size=(BOOTSTRAPS, len(pivot)))
    ratios = np.median(a[indices], axis=1) / np.median(b[indices], axis=1)
    differences = np.median(a[indices], axis=1) - np.median(b[indices], axis=1)
    return {
        "n_paired_blocks": int(len(pivot)),
        "ratio": float(np.median(a) / np.median(b)),
        "ratio_ci_low": float(np.quantile(ratios, 0.025)),
        "ratio_ci_high": float(np.quantile(ratios, 0.975)),
        "difference_s": float(np.median(a) - np.median(b)),
        "difference_ci_low_s": float(np.quantile(differences, 0.025)),
        "difference_ci_high_s": float(np.quantile(differences, 0.975)),
    }


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_cols = ["experiment", "dataset", "task", "condition"]
    for keys, group in raw.groupby(group_cols, sort=True):
        values = group["elapsed_s"].to_numpy(float)
        low, high = bootstrap_stat(values, "median", "|".join(keys))
        payload_values = group["payload_bytes"].dropna().unique()
        chunk_values = group["chunk_count"].dropna().unique()
        rows.append(
            {
                **dict(zip(group_cols, keys, strict=True)),
                "n": len(values),
                "median_s": float(np.median(values)),
                "q1_s": float(np.quantile(values, 0.25)),
                "q3_s": float(np.quantile(values, 0.75)),
                "median_ci_low_s": low,
                "median_ci_high_s": high,
                "payload_bytes": int(payload_values[0]) if len(payload_values) else np.nan,
                "chunk_count": int(chunk_values[0]) if len(chunk_values) else np.nan,
                "checksum_count": int(group["output_sha256"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def make_contrasts(raw: pd.DataFrame, summary: pd.DataFrame) -> dict[str, Any]:
    contrasts: dict[str, Any] = {
        "bootstrap_resamples": BOOTSTRAPS,
        "metadata": {},
        "multiscale": {},
        "beef_chunks": {},
    }
    metadata = raw[raw.experiment == "metadata"]
    for dataset, group in metadata.groupby("dataset"):
        ome_attribute = paired_bootstrap(
            group,
            "ome-pyramid-generic",
            "plain-pyramid-generic",
            f"metadata-attribute-{dataset}",
        )
        semantic_vs_generic = paired_bootstrap(
            group,
            "ome-ngff-discovery",
            "ome-pyramid-generic",
            f"metadata-semantic-generic-{dataset}",
        )
        semantic_vs_direct = paired_bootstrap(
            group,
            "ome-ngff-discovery",
            "direct-known-array",
            f"metadata-semantic-direct-{dataset}",
        )
        contrasts["metadata"][dataset] = {
            "ome_attribute_same_work": ome_attribute,
            "semantic_reader_vs_ome_generic": semantic_vs_generic,
            "semantic_reader_vs_direct": semantic_vs_direct,
            "interpretation": (
                "The plain-versus-OME generic-group contrast uses the same Zarr API and "
                "returned work and isolates the OME root attribute. The official OME "
                "reader contrasts include additional semantic work and API overhead."
            ),
        }

    multiscale = raw[raw.experiment == "multiscale"]
    for (dataset, task), group in multiscale.groupby(["dataset", "task"]):
        stored = "stored-level4" if task == "overview" else "stored-level2"
        result = paired_bootstrap(
            group,
            "level0-on-demand",
            stored,
            f"multiscale-{dataset}-{task}",
        )
        condition_summary = summary[
            (summary.experiment == "multiscale")
            & (summary.dataset == dataset)
            & (summary.task == task)
        ].set_index("condition")
        result.update(
            {
                "stored_condition": stored,
                "latency_reduction_percent": 100.0 * (1.0 - 1.0 / result["ratio"]),
                "payload_ratio": float(
                    condition_summary.loc["level0-on-demand", "payload_bytes"]
                    / condition_summary.loc[stored, "payload_bytes"]
                ),
                "chunk_object_ratio": float(
                    condition_summary.loc["level0-on-demand", "chunk_count"]
                    / condition_summary.loc[stored, "chunk_count"]
                ),
                "exact_output_checksum_match": (
                    group.groupby("condition")["output_sha256"].first().nunique() == 1
                ),
            }
        )
        contrasts["multiscale"][f"{dataset}-{task}"] = result

    beef = raw[raw.experiment == "beef-chunks"]
    for task, group in beef.groupby("task"):
        contrasts["beef_chunks"][task] = {}
        for condition in sorted(set(group.condition) - {"balanced"}):
            result = paired_bootstrap(
                group,
                condition,
                "balanced",
                f"beef-{task}-{condition}",
            )
            result["latency_change_percent"] = 100.0 * (result["ratio"] - 1.0)
            contrasts["beef_chunks"][task][condition] = result
    return contrasts


def style_axes(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_design() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, color: str) -> None:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=1.1, edgecolor=color, facecolor=color + "14"
        )
        ax.add_patch(patch)
        ax.text(x + 0.16, y + h - 0.24, title, fontsize=8.1, fontweight="bold", color=color, va="top")
        ax.text(x + 0.16, y + h - 0.68, body, fontsize=7.0, color="#2F2F2F", va="top", linespacing=1.2)

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.0, color="#666666"))

    box(0.15, 5.2, 2.35, 1.25, "Canonical float64 cube", "Identical logical values\n(bands, y, x)", "#3B5BA5")
    box(3.0, 5.2, 2.75, 1.25, "Matched Zarr payload", "Copied array metadata;\nhard-linked chunks", "#D97706")
    box(6.25, 5.2, 3.6, 1.25, "OME-NGFF semantic layer", "cyx axes, ordered levels,\ncoordinate transforms", "#2F855A")
    arrow(2.5, 5.82, 3.0, 5.82)
    arrow(5.75, 5.82, 6.25, 5.82)

    box(0.15, 2.65, 2.85, 1.45, "A. Metadata ablation", "Plain vs OME same-work group\nplus semantic discovery", "#6B46C1")
    box(3.55, 2.65, 2.85, 1.45, "B. Stored-level contrast", "Level-0 recomputation vs\nlevel-specific arrays/chunks", "#0072B2")
    box(6.95, 2.65, 2.9, 1.45, "C. Chunk ablation", "Three genuine OME stores;\nidentical Beef values", "#D55E00")
    arrow(5.0, 5.2, 1.58, 4.1)
    arrow(5.0, 5.2, 4.98, 4.1)
    arrow(5.0, 5.2, 8.38, 4.1)

    box(1.45, 0.3, 3.1, 1.25, "Measured outcomes", "Latency • intersected payload\nchunk objects • exact checksums", "#4A5568")
    box(5.45, 0.3, 3.2, 1.25, "Out-of-core Geo", "41.58 GiB logical cube\nmean spectrum in fresh processes", "#4A5568")
    arrow(2.95, 2.65, 2.95, 1.5)
    arrow(6.35, 2.65, 6.7, 1.5)
    arrow(8.4, 2.65, 7.7, 1.5)
    save_figure(fig, FIGURE_PATHS["design"])


def figure_metadata(summary: pd.DataFrame, contrasts: dict[str, Any]) -> None:
    frame = summary[summary.experiment == "metadata"].copy()
    datasets = ["Beef", "Canola", "Geo"]
    conditions = [
        "direct-known-array",
        "plain-pyramid-generic",
        "ome-pyramid-generic",
        "ome-ngff-discovery",
    ]
    labels = [
        "Known array path",
        "Plain pyramid (generic)",
        "OME pyramid (generic)",
        "OME semantic reader",
    ]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(datasets))
    width = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width
    for offset, condition, label in zip(offsets, conditions, labels, strict=True):
        subset = frame[frame.condition == condition].set_index("dataset").loc[datasets]
        med = subset.median_s.to_numpy() * 1000
        low = (subset.median_s - subset.median_ci_low_s).to_numpy() * 1000
        high = (subset.median_ci_high_s - subset.median_s).to_numpy() * 1000
        ax.bar(x + offset, med, width=width * 0.92, color=COLORS[condition], label=label)
        ax.errorbar(x + offset, med, yerr=np.vstack([low, high]), fmt="none", ecolor="#333333", capsize=2, lw=0.8)
    ax.set_ylabel("Open and inspect latency (ms)")
    ax.set_xticks(x, datasets)
    ax.set_title("Same-work metadata ablation and semantic-reader cost", pad=12)
    ax.legend(frameon=False, ncol=2, fontsize=7.8, loc="upper left")
    ymax = max(4.4, frame.median_ci_high_s.max() * 1000 * 1.24)
    ax.set_ylim(0, ymax)
    for idx, dataset in enumerate(datasets):
        c = contrasts["metadata"][dataset]["semantic_reader_vs_ome_generic"]
        ax.text(
            idx,
            ymax * 0.82,
            f"semantic +{c['difference_s']*1000:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#2F855A",
        )
    fig.text(
        0.08,
        0.02,
        "Plain/OME generic bars use the same API and returned work; only the OME root attribute differs.\n"
        "The semantic reader additionally returns ordered levels, cyx axes, and transformations.",
        fontsize=8,
        va="bottom",
        color="#444444",
    )
    style_axes(ax)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_figure(fig, FIGURE_PATHS["metadata"])


def figure_multiscale(summary: pd.DataFrame) -> None:
    frame = summary[summary.experiment == "multiscale"].copy()
    datasets = ["Beef", "Canola", "Geo"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2), sharex="col")
    for row, task in enumerate(["overview", "viewport"]):
        stored = "stored-level4" if task == "overview" else "stored-level2"
        task_title = "Full overview (level 4)" if task == "overview" else "Fixed 64 × 64 viewport (level 2)"
        task_frame = frame[frame.task == task]
        x = np.arange(len(datasets))
        width = 0.34
        for offset, condition, label in [
            (-width / 2, "level0-on-demand", "Level 0 + exact resampling"),
            (width / 2, stored, "Stored-level configuration"),
        ]:
            subset = task_frame[task_frame.condition == condition].set_index("dataset").loc[datasets]
            med = subset.median_s.to_numpy() * 1000
            low = (subset.median_s - subset.median_ci_low_s).to_numpy() * 1000
            high = (subset.median_ci_high_s - subset.median_s).to_numpy() * 1000
            axes[row, 0].bar(x + offset, med, width=width * 0.92, color=COLORS[condition], label=label)
            axes[row, 0].errorbar(x + offset, med, yerr=np.vstack([low, high]), fmt="none", ecolor="#333", capsize=2, lw=0.8)
            payload = subset.payload_bytes.to_numpy() / 1_000_000
            bars = axes[row, 1].bar(x + offset, payload, width=width * 0.92, color=COLORS[condition], label=label)
            for bar, chunks in zip(bars, subset.chunk_count.astype(int), strict=True):
                axes[row, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.08, f"{chunks}", ha="center", va="bottom", fontsize=7)
        axes[row, 0].set_yscale("log")
        axes[row, 1].set_yscale("log")
        axes[row, 0].set_ylabel("Latency (ms, log)")
        axes[row, 1].set_ylabel("Intersected payload proxy (MB, log)")
        axes[row, 0].set_title(task_title)
        axes[row, 1].set_title(task_title + " — payload")
        for ax in axes[row]:
            ax.set_xticks(x, datasets)
            style_axes(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    save_figure(fig, FIGURE_PATHS["multiscale"])


def figure_chunks(summary: pd.DataFrame) -> None:
    frame = summary[summary.experiment == "beef-chunks"].copy()
    labels = ["full-spectrum tile", "balanced", "shallow-spectrum/large-spatial tile"]
    short = ["(510,64,64)", "(128,128,256)", "(64,256,256)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9))
    for ax, task, title in zip(
        axes,
        ["single-band", "all-band-crop"],
        ["Single full-resolution channel plane", "All-channel 128 × 128 crop"],
        strict=True,
    ):
        subset = frame[frame.task == task].set_index("condition").loc[labels]
        med = subset.median_s.to_numpy() * 1000
        low = (subset.median_s - subset.median_ci_low_s).to_numpy() * 1000
        high = (subset.median_ci_high_s - subset.median_s).to_numpy() * 1000
        bars = ax.bar(np.arange(3), med, color=[COLORS[item] for item in labels], width=0.68)
        ax.errorbar(np.arange(3), med, yerr=np.vstack([low, high]), fmt="none", ecolor="#333", capsize=2, lw=0.8)
        for bar, chunks, payload in zip(bars, subset.chunk_count.astype(int), subset.payload_bytes / 1_000_000, strict=True):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.015, f"{chunks} chunks\n{payload:.1f} MB", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(np.arange(3), short, rotation=18, ha="right")
        ax.set_ylabel("Warm materialization latency (ms)")
        ax.set_title(title, pad=12)
        ax.set_ylim(0, max(med) * 1.18)
        style_axes(ax)
    fig.tight_layout()
    save_figure(fig, FIGURE_PATHS["chunks"])


def figure_out_of_core(geo: dict[str, Any]) -> None:
    runs = geo["timed_runs"]
    logical_gib = runs[0]["logical_bytes"] / 2**30
    peak_gib = np.median([item["peak_rss_bytes"] for item in runs]) / 2**30
    times = [item["wall_s"] for item in runs]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.55))
    bars = axes[0].bar([0, 1], [logical_gib, peak_gib], color=["#E45756", "#4C78A8"], width=0.6)
    axes[0].set_xticks([0, 1], ["Logical cube", "Peak RSS"])
    axes[0].set_ylabel("GiB")
    axes[0].set_title("Geo exceeds RAM but streams by chunks")
    for bar, value in zip(bars, [logical_gib, peak_gib], strict=True):
        axes[0].text(bar.get_x()+bar.get_width()/2, value+0.6, f"{value:.2f}", ha="center", fontsize=8.5)
    axes[0].axhline(24, color="#777", ls="--", lw=1)
    axes[0].text(1.47, 24.5, "24 GiB RAM", ha="right", fontsize=7.5, color="#555")
    axes[1].plot([1, 2, 3], times, marker="o", color="#2F855A", lw=1.5)
    axes[1].set_xticks([1, 2, 3])
    axes[1].set_xlabel("Fresh-process timed run")
    axes[1].set_ylabel("Wall time (s)")
    axes[1].set_title("Full-cube mean spectrum")
    axes[1].set_ylim(0, max(times) * 1.28)
    axes[1].text(0.98, 0.05, f"median {np.median(times):.2f} s\nidentical checksum",
                 transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8)
    for ax in axes:
        style_axes(ax)
    fig.tight_layout()
    save_figure(fig, FIGURE_PATHS["out_of_core"])


def write_results(
    summary: pd.DataFrame,
    contrasts: dict[str, Any],
    stores: dict[str, Any],
    geo: dict[str, Any],
) -> None:
    def ms(dataset: str, task: str, condition: str) -> float:
        row = summary[
            (summary.dataset == dataset)
            & (summary.task == task)
            & (summary.condition == condition)
        ].iloc[0]
        return float(row.median_s * 1000)

    lines = [
        "# OME-NGFF-specific benchmark results",
        "",
        "These results separate OME-NGFF semantic discovery from Zarr chunking and from the existence of a precomputed pyramid.",
        "",
        "## Metadata discovery",
        "",
    ]
    for dataset in ["Beef", "Canola", "Geo"]:
        c = contrasts["metadata"][dataset]["semantic_reader_vs_direct"]
        attribute = contrasts["metadata"][dataset]["ome_attribute_same_work"]
        lines.append(
            f"- **{dataset}:** direct known-array open {ms(dataset, 'open-and-inspect', 'direct-known-array'):.3f} ms; "
            f"plain/OME same-work generic opens {ms(dataset, 'open-and-inspect', 'plain-pyramid-generic'):.3f}/"
            f"{ms(dataset, 'open-and-inspect', 'ome-pyramid-generic'):.3f} ms "
            f"(OME minus plain {attribute['difference_s']*1000:.3f} ms; "
            f"95% CI {attribute['difference_ci_low_s']*1000:.3f} to {attribute['difference_ci_high_s']*1000:.3f}); "
            f"OME discovery {ms(dataset, 'open-and-inspect', 'ome-ngff-discovery'):.3f} ms; "
            f"semantic-reader versus known-path difference {c['difference_s']*1000:.3f} ms "
            f"(95% CI {c['difference_ci_low_s']*1000:.3f}–{c['difference_ci_high_s']*1000:.3f})."
        )
    lines += [
        "",
        "The same-work plain-versus-OME generic-group comparison isolates the OME root attribute. The official OME reader returned five ordered levels, `c,y,x` axes, and per-level coordinate transformations, while its total latency also includes reader/API work.",
        "",
        "## Multiscale access",
        "",
    ]
    for dataset in ["Beef", "Canola", "Geo"]:
        c = contrasts["multiscale"][f"{dataset}-overview"]
        lines.append(
            f"- **{dataset} overview:** stored level 4 {ms(dataset, 'overview', 'stored-level4'):.3f} ms versus "
            f"level-0 read plus exact resampling {ms(dataset, 'overview', 'level0-on-demand'):.3f} ms; "
            f"{c['ratio']:.1f}× speedup (95% CI {c['ratio_ci_low']:.1f}–{c['ratio_ci_high']:.1f}), "
            f"an on-demand/stored compressed-payload ratio of {c['payload_ratio']:.1f}:1 and "
            f"chunk-object ratio of {c['chunk_object_ratio']:.1f}:1."
        )
    lines += [
        "",
        "Every stored overview and viewport was exactly equal to the corresponding nearest-neighbour recomputation (one SHA-256 per dataset/task across both conditions). Each stored level is a complete configuration with reduced resolution and level-specific chunks, so this is not a scale-only or OME-only contrast.",
        "",
        "## Task-aligned chunks in genuine OME-NGFF stores",
        "",
    ]
    for task in ["single-band", "all-band-crop"]:
        lines.append(f"- **{task}:**")
        for condition in ["full-spectrum tile", "balanced", "shallow-spectrum/large-spatial tile"]:
            row = summary[
                (summary.experiment == "beef-chunks")
                & (summary.task == task)
                & (summary.condition == condition)
            ].iloc[0]
            lines.append(
                f"  - {condition}: {row.median_s*1000:.2f} ms; {int(row.chunk_count)} chunks; {row.payload_bytes/1e6:.1f} MB compressed payload."
            )
    wrapper_totals = [item["wrapper_total_new_bytes"] for item in stores["beef_ome_wrappers"]]
    lines += [
        "",
        f"The three generated wrappers add {min(wrapper_totals):,}–{max(wrapper_totals):,} newly allocated metadata/marker bytes in total; every child chunk is a hard link to the validated plain-Zarr control.",
        "",
        "## Geo out-of-core workload",
        "",
    ]
    runs = geo["timed_runs"]
    lines.append(
        f"The full `(178, 1024, 30618)` float64 cube is {runs[0]['logical_bytes']/2**30:.2f} GiB. "
        f"A complete mean spectrum took a median {np.median([r['wall_s'] for r in runs]):.2f} s across three fresh-process warm-cache runs "
        f"with median peak RSS {np.median([r['peak_rss_bytes'] for r in runs])/2**30:.2f} GiB. "
        "All runs produced the same mean-spectrum SHA-256, and the untimed validation pass matched the recorded full logical-cube integrity hash."
    )
    lines += [
        "",
        "## Storage preparation burden",
        "",
    ]
    for item in stores["ome_ngff_pyramids"]:
        lines.append(
            f"- **{item['dataset']}:** {item['total_stored_bytes']/2**30:.2f} GiB total, "
            f"{item['pyramid_overhead_percent_of_base']:.2f}% pyramid overhead over level 0, "
            f"{item['total_file_count']:,} files."
        )
    lines += [
        "",
        "Full conversion wall time and conversion peak memory were not recorded when these source stores were created and remain unmeasured.",
        "",
        "## Claim boundary",
        "",
        "- OME-NGFF-specific: standardized discovery of axes, ordered levels, and coordinate transformations.",
        "- Stored-level configuration: lower overview/viewport latency and smaller intersected compressed-payload/chunk-object proxies; level-specific chunking is part of the contrast.",
        "- Zarr-specific: task-dependent chunk and codec behavior and out-of-core selective access.",
        "- Not tested: WAN/cloud access, cold cache, GUI display latency, or interoperability in a second independent OME-NGFF reader.",
        "- Spectral caveat: wavelength vectors are absent for Canola and stored as custom root attributes for Beef/Geo, not as standardized NGFF spectral coordinates.",
        "",
    ]
    RESULTS_PATH.write_text("\n".join(lines))


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    stores = json.loads(STORE_PATH.read_text())
    geo = json.loads(GEO_PATH.read_text())
    summary = summarize(raw)
    summary.to_csv(SUMMARY_PATH, index=False)
    contrasts = make_contrasts(raw, summary)
    contrasts["geo_out_of_core"] = {
        "timed_runs": len(geo["timed_runs"]),
        "median_wall_s": float(np.median([r["wall_s"] for r in geo["timed_runs"]])),
        "median_peak_rss_bytes": float(np.median([r["peak_rss_bytes"] for r in geo["timed_runs"]])),
        "logical_bytes": int(geo["timed_runs"][0]["logical_bytes"]),
        "logical_to_peak_rss_ratio": float(
            geo["timed_runs"][0]["logical_bytes"]
            / np.median([r["peak_rss_bytes"] for r in geo["timed_runs"]])
        ),
        "mean_checksum_stable": len({r["mean_spectrum_sha256"] for r in geo["timed_runs"]}) == 1,
        "logical_sha256_validated": geo["validation"]["logical_sha256"] == "44ad604090ba144eec17226986c011cca9a9d3e35677c79aaaf1343cf330c9aa",
    }
    CONTRASTS_PATH.write_text(json.dumps(contrasts, indent=2) + "\n")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
        }
    )
    figure_design()
    figure_metadata(summary, contrasts)
    figure_multiscale(summary)
    figure_chunks(summary)
    figure_out_of_core(geo)
    write_results(summary, contrasts, stores, geo)
    print(f"Wrote {SUMMARY_PATH}")
    print(f"Wrote {CONTRASTS_PATH}")
    print(f"Wrote {RESULTS_PATH}")
    for path in FIGURE_PATHS.values():
        print(f"Wrote {path} and {path.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
