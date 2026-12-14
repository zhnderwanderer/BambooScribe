"""Lock choices across three training-pair seeds before any held-out scoring."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean

from .experiment import digest, write_json

SEEDS = [42,123,2026]
SPLITS = Path('splits/archive_pilot')
OUT = Path('results')
LOCK = OUT/'cohort_lock.json'
METRIC = 'E2_classic_kissme_svm'


def load(path):
    return json.loads(path.read_text())


def fit_hard():
    for ratio in (25,50):
        target = OUT/f'hard_{ratio}'
        target.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            if (target/f'seed-{seed}/locked_runs.json').exists():
                continue
            command = [sys.executable,'-m','bambooscribe.experiment','train','--seed',str(seed),
                       '--family-set','metric','--train-pairs',f'splits/hard_{ratio}/train_{seed}.csv',
                       '--val-pairs',str(SPLITS/'val.csv'),'--output',str(target)]
            with (target/f'train_{seed}.log').open('w') as log:
                subprocess.run(command,check=True,stdout=log)


def build_lock():
    records, checks = {}, {}
    plans = [('archive_pilot',''), ('hard_25','hard25'), ('hard_50','hard50'), ('archive_pilot_frozen','')]
    for folder, alias in plans:
        directory = OUT/folder
        locks = [directory/f'seed-{s}/locked_runs.json' for s in SEEDS]
        batches = [load(p) for p in locks]
        train_folder = Path('splits')/(folder if alias else 'archive_pilot')
        for batch,p,s in zip(batches,locks,SEEDS):
            if any((p.parent/label).exists() for label in ('test_balanced','test_natural')):
                raise ValueError(f'Test evaluation already exists prior to new lock: {p.parent}')
            checks[str(p)] = digest(p)
            if (batch['train_pairs_sha256'] != digest(train_folder/f'train_{s}.csv')
                or batch['val_pairs_sha256'] != digest(SPLITS/'val.csv') or batch['pair_seed'] != s):
                raise ValueError('Training lock does not belong to final comparison protocol')
        for name in batches[0]['models']:
            vals = [b['models'][name]['validation'] for b in batches]
            records[alias or name] = dict(directory=str(directory),model=name,
                  val_ba=mean(v['balanced_accuracy'] for v in vals),val_auc=mean(v['auc'] for v in vals))
    def choose(names):
        return max(names,key=lambda n:(records[n]['val_ba'],records[n]['val_auc']))
    classic = choose(['B2_hog_svm','B3_classic_svm',METRIC,'hard25','hard50'])
    frozen = choose([k for k,r in records.items() if r['directory'].endswith('_frozen')])
    manifest = load(SPLITS/'protocol.json')
    return dict(protocol=str(SPLITS), seeds=SEEDS, selected=dict(classic=classic,frozen=frozen),
                selection='mean validation balanced accuracy, then mean validation AUC, then listed order',
                candidates=records,fit_lock_sha256=checks,protocol_sha256=digest(SPLITS/'protocol.json'),
                test_sha256={k:manifest['sha256'][k+'.csv'] for k in ('test_balanced','test_natural')},
                budget_dirs={str(n):str(OUT/f'budget_{n}') for n in [500,1500]} | {'3000':str(OUT/'archive_pilot')})


def evaluate():
    lock=load(LOCK)
    if digest(SPLITS/'protocol.json')!=lock['protocol_sha256']:
        raise ValueError('Split metadata changed after locking')
    for path,sha in lock['fit_lock_sha256'].items():
        if digest(path)!=sha:
            raise ValueError(f'Fit lock changed: {path}')
    for directory in sorted({c['directory'] for c in lock['candidates'].values()}):
        for seed in SEEDS:
            batch = Path(directory)/f'seed-{seed}'
            for name,sha in lock['test_sha256'].items():
                pairs = SPLITS/(name+'.csv')
                if digest(pairs)!=sha:
                    raise ValueError(f'Test manifest changed: {pairs}')
                metrics = batch/name/'metrics.json'
                if metrics.is_file():
                    m=load(metrics)
                    if m['test_pairs_sha256']!=sha or m['validation_lock_sha256']!=digest(batch/'locked_runs.json'):
                        raise ValueError('Existing result has different provenance')
                    continue
                cmd=[sys.executable,'-m','bambooscribe.experiment','test','--seed',str(seed),
                     '--evaluation',name,'--test-pairs',str(pairs),'--output',directory]
                if directory.endswith('_frozen'):
                    for family in ('resnet50','dinov2'):
                        cmd += ['--embedding',f'{family}=artifacts/features/{family}.npz']
                subprocess.run(cmd,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train-hard','lock','test'])
    action=parser.parse_args().action
    if action=='train-hard':
        fit_hard()
    elif action=='lock':
        if LOCK.exists():
            raise FileExistsError(f'The cohort is already locked at {LOCK}')
        data=build_lock()
        write_json(LOCK,data)
        print(data['selected'])
    else:
        evaluate()


if __name__=='__main__':
    main()
