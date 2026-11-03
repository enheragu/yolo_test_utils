#!/usr/bin/env python3
# encoding: utf-8
"""
Headless CLI that exports, as JSON, the precision-recall curves a preset draws in p90 mode.

For each variance group of the preset it writes the point-wise p90 curve that the GUI computes
(PercentileManager, bounded to [0, 1] and NaN beyond the recall the replications reach), the recall
at which the train_compare tab cuts it when plotting (maximum of the p90 recall curve), and the
replications it comes from (cache key, mAP50, maximum recall). The figure scripts and verifiers of
the papers read this file, so their curves are exactly the GUI ones.

Usage (from the repository root, like gui_render_preset.py):
    python src/gui_export_pr_curves.py --preset gui_presets/.../foo.yaml --output foo_pr.json --load_from_cache
"""

import os
import sys
import json
import math
import argparse

sys.path.append('.')
import src  # noqa: F401  — initializes path entries like gui_plot_results does

from GUI.dataset_manager import DataSetHandler
from GUI.percentile_manager import PercentileManager
from GUI.preset_manager import load_preset

PERCENTILE = 90


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--preset', required=True, help='Path to a preset YAML file')
    parser.add_argument('--output', required=True, help='JSON file to write')
    parser.add_argument('--load_from_cache', action='store_true',
                        help='Use cached data without checking the complete data (same as GUI flag).')
    args = parser.parse_args()

    preset = load_preset(args.preset)
    if preset is None:
        sys.exit(f'Cannot read preset {args.preset}')
    groups = (preset.get('selection') or {}).get('variance_groups') or []
    handler = DataSetHandler(update_cache=False, load_from_cache=args.load_from_cache,
                             lazy_load=True, start_background=False)
    members = {g: sorted(k for k in handler.keys() if k.startswith(f'{g}/')) for g in groups}

    mgr = PercentileManager()
    mgr.inject_groups({g: keys for g, keys in members.items() if keys}, handler, PERCENTILE)
    out = {'preset': os.path.abspath(args.preset), 'percentile': PERCENTILE, 'groups': {}}
    for g, keys in members.items():
        reps = [handler[k] for k in keys]
        synth = handler[f'__p{PERCENTILE}_{g}'] if keys else {}
        curve = (synth.get('pr_data_best') or {}).get('py_plot', [[]])[0]
        out['groups'][g] = {
            'keys': keys,
            'mAP50': [d['validation_best']['data']['all']['mAP50'] for d in reps],
            'max_recall': [max(d['pr_data_best']['r_plot'][0]) for d in reps],
            f'p{PERCENTILE}': [None if v is None or math.isnan(v) else v for v in curve],
            f'p{PERCENTILE}_plot_cut': max((synth.get('pr_data_best') or {}).get('r_plot', [[0.0]])[0]),
        }
    mgr.cleanup(handler)

    with open(args.output, 'w') as f:
        json.dump(out, f)
    print(f'{len(groups)} groups -> {args.output}')


if __name__ == '__main__':
    main()
