"""Portable entry point for the data-free sharding reproduction supplement."""
import argparse
from pathlib import Path
import sys

import sharding_benchmark as experiment

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-root',required=True,type=Path,
                    help='Directory containing the original Beef_canonical.npy')
parser.add_argument('--output',type=Path,default=ROOT/'sharding_results_reproduced')
parser.add_argument('--blocks',type=int,default=30)
args=parser.parse_args()
experiment.DATA=args.data_root.resolve()
experiment.HISTORICAL=ROOT/'inputs/selection_manifest.json'
sys.argv=[sys.argv[0],'--run','--blocks',str(args.blocks),'--output',str(args.output)]
experiment.main()
