"""Validation learning curves of the preselected classical metric SVM."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from .split import controlled_pairs


def main():
    folder = Path('splits/archive_pilot')
    images = pd.read_csv(folder/'images.csv',dtype=str)
    train = images[images.split=='train']
    for n in (500, 1500):
        output = Path(f'results/budget_{n}')
        dest = Path(f'splits/budget_{n}')
        dest.mkdir(parents=True,exist_ok=True)
        for seed in (42,123,2026):
            manifest = dest/f'train_{seed}.csv'
            controlled_pairs(train,n,seed).to_csv(manifest,index=False)
            if (output/f'seed-{seed}/locked_runs.json').exists():
                continue
            subprocess.run([sys.executable,'-m','bambooscribe.experiment','train','--family-set','metric',
                            '--seed',str(seed),'--train-pairs',str(manifest),'--val-pairs',str(folder/'val.csv'),
                            '--output',str(output)],check=True)
if __name__ == '__main__':
    main()
