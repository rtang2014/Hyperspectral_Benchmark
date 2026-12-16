"""Historical line/heatmap styling, using only the new 30-block observations."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/ome-figure4-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MultipleLocator
import numpy as np

HERE = Path(__file__).resolve().parent
LAYOUTS = ('full_spectrum', 'balanced', 'shallow_spectrum')
COLORS = ('#B85C4D', '#D99836', '#2F8095')
LABELS = ('Full-spectrum', 'Balanced', 'Shallow-spectrum')
CHANNELS = (0, 63, 64, 255, 509)
POSITIONS = ('origin_aligned', 'center', 'far_edge', 'boundary_offset')


def generate(results, output):
    output.mkdir(parents=True, exist_ok=True)
    with (results / 'raw_timings.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((results / 'summary.json').read_text())
    assert len(rows) == 1530 and summary['blocks'] == 30
    times = {}
    for row in rows:
        key = (row['case'], row['condition'])
        times.setdefault(key, {})
        block = int(row['block'])
        assert block not in times[key]
        times[key][block] = float(row['elapsed_s']) * 1000
    assert len(times) == 51
    for key, values in list(times.items()):
        assert sorted(values) == list(range(30))
        times[key] = np.array([values[b] for b in range(30)])
        assert np.isclose(np.median(times[key]), summary['cases'][key[0]]['median_ms'][key[1]], rtol=1e-12)
    draws = np.random.default_rng(20261017).integers(0, 30, size=(10000, 30))
    # Confirm the exact estimator and resampling already reported in October.
    for case, entry in summary['cases'].items():
        for name, contrast in entry['contrasts'].items():
            numerator, denominator = name.split('_over_')
            ratios = times[case, numerator] / times[case, denominator]
            bounds = np.quantile(np.median(ratios[draws], axis=1), [.025, .975])
            assert np.isclose(np.median(ratios), contrast['median_ratio'], rtol=1e-12)
            assert np.allclose(bounds, contrast['ci95'], rtol=1e-12)

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 11,
        'axes.titlesize': 14, 'axes.labelsize': 11.5,
        'xtick.labelsize': 11, 'ytick.labelsize': 11,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .8, 'svg.fonttype': 'none',
        'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    })
    fig, (plane, heat) = plt.subplots(1, 2, figsize=(11.5, 7.2),
                                    gridspec_kw={'width_ratios': [1, 1.18]})
    fig.subplots_adjust(left=.082, right=.985, top=.905, bottom=.145, wspace=.64)
    records = []
    x = np.arange(len(CHANNELS))
    for layout, color, label in zip(LAYOUTS, COLORS, LABELS):
        median, lower, upper = [], [], []
        for channel in CHANNELS:
            case = f'Beef/single_band/c{channel}'
            values = times[case, layout]
            mid = float(np.median(values))
            lo, hi = np.quantile(np.median(values[draws], axis=1), [.025, .975])
            median.append(mid); lower.append(lo); upper.append(hi)
            records.append(dict(panel='channel_planes', case=case, layout=layout,
                                reference='', estimate=mid, ci95_low=lo, ci95_high=hi, unit='ms'))
        plane.errorbar(x, median, yerr=[np.array(median)-lower, np.array(upper)-median],
                       color=color, marker='o', ms=6, lw=1.9, elinewidth=1.1,
                       capsize=3, capthick=1.1, label=label, zorder=3)
    plane.set(xticks=x, xticklabels=[str(c) for c in CHANNELS], xlim=(-.2, 4.2),
              ylim=(0, 780), xlabel='Channel index', ylabel='Plane latency (ms)',
              title='Five channel planes')
    plane.yaxis.set_major_locator(MultipleLocator(100))
    plane.grid(axis='y', color='#EAEAEA', lw=.9, zorder=0)
    plane.legend(frameon=False, loc='center right', fontsize=11, handlelength=2)
    plane.text(0, 1.065, '(a)', transform=plane.transAxes, fontsize=12, weight='bold')

    crop_cases = [f'Beef/all_band_crop/s{size}/{position}'
                  for size in (64, 128, 256) for position in POSITIONS]
    ratios = np.zeros((12, 3))
    cells = {}
    for i, case in enumerate(crop_cases):
        reference = min(LAYOUTS, key=lambda name: float(np.median(times[case, name])))
        for j, layout in enumerate(LAYOUTS):
            values = times[case, layout] / times[case, reference]
            mid = float(np.median(values))
            lo, hi = np.quantile(np.median(values[draws], axis=1), [.025, .975])
            ratios[i, j] = mid
            cells[i, j] = (layout == reference, mid, lo, hi)
            records.append(dict(panel='crop_ratios', case=case, layout=layout,
                                reference=reference, estimate=mid, ci95_low=lo,
                                ci95_high=hi, unit='paired_ratio'))
    norm = LogNorm(vmin=1, vmax=16)
    cmap = plt.get_cmap('YlOrBr')
    heat.imshow(ratios, cmap=cmap, norm=norm, aspect='auto', interpolation='none')
    for (i, j), (reference, mid, lo, hi) in cells.items():
        red, green, blue, _ = cmap(norm(mid))
        color = 'white' if (.2126*red + .7152*green + .0722*blue) < .50 else '#252525'
        heat.text(j, i-.115, f'{mid:.2f}', ha='center', va='center', color=color,
                  fontsize=13, weight='bold' if reference else 'normal')
        heat.text(j, i+.205, 'reference' if reference else f'[{lo:.2f}, {hi:.2f}]',
                  ha='center', va='center', fontsize=7.4, color=color)
    for boundary in (3.5, 7.5):
        heat.axhline(boundary, color='white', lw=3)
    names = {'origin_aligned': 'origin', 'center': 'center',
             'far_edge': 'edge', 'boundary_offset': 'boundary'}
    ylabels = [f'{size} · {names[position]}' + (' *' if size == 256 and position == 'origin_aligned' else '')
               for size in (64, 128, 256) for position in POSITIONS]
    heat.set(xticks=range(3), xticklabels=['Full\nspectrum', 'Balanced', 'Shallow\nspectrum'],
             yticks=range(12), yticklabels=ylabels,
             ylabel='Square crop side (pixels) · position',
             title='Paired crop latency / row reference')
    heat.tick_params(axis='both', length=0, pad=6)
    heat.spines[['top', 'right']].set_visible(True)
    heat.text(0, 1.065, '(b)', transform=heat.transAxes, fontsize=12, weight='bold')
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'figure4_30block_historical_style.{extension}', dpi=400,
                    bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
    with (output / 'figure4_plotted_values.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    print(json.dumps({'timings_verified': len(rows), 'published_contrasts_and_CIs_verified': 51,
                      'plotted_channel_points': 15, 'plotted_crop_cells': 36,
                      'output': str(output)}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE.parent / 'ome_revision_2026-10-17/chunk_results')
    parser.add_argument('--output', type=Path, default=HERE)
    args = parser.parse_args()
    generate(args.results, args.output)
