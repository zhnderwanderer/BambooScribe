"""Split recovered archive images first, then draw unique unordered pairs."""
import argparse
import hashlib
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def components(table, columns, edges=()):
    """Transitive union across independently supported identity clues."""
    parent = {key: key for key in table.image_id}
    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for col in columns:
        if col not in table:
            continue
        first = {}
        if col == 'original_image_id':
            first.update({key:key for key in table.image_id})
        for key, value in zip(table.image_id, table[col]):
            if pd.isna(value) or not str(value).strip():
                continue
            other = first.setdefault(value, key)
            a, b = sorted([root(key), root(other)])
            parent[b] = a
    for left, right in edges:
        if left not in parent or right not in parent:
            raise ValueError('Unknown endpoint in extra near-copy screen')
        lo, hi = sorted((root(left), root(right)))
        parent[hi] = lo
    return table.image_id.map(root)


def split_images(raw, seed, edges=()):
    raw = raw.astype('string').fillna('').copy().sort_values('image_id')
    required = ['image_id','path','scribe_id','source_split','sha256','duplicate_group']
    for col in required:
        if col not in raw or raw[col].eq('').any():
            raise ValueError(f'Missing audited column or values in {col}')
    if not raw.image_id.is_unique or not raw.path.is_unique or not len(raw):
        raise ValueError('No unique audited archive image inventory supplied')
    if set(raw.source_split) != {'train', 'test'}:
        raise ValueError('Expected the two documented historical archive folders')
    raw['family'] = components(raw, ['sha256','duplicate_group','original_image_id'], edges)
    # Retain one image per candidate family. Quarantine mixed labels and families
    # spanning the archived train/test boundary to avoid introducing either bias.
    family = raw.groupby('family')
    conflict = family.scribe_id.transform('nunique').gt(1)
    cross = family.source_split.transform('nunique').gt(1)
    known_aug = raw.get('is_augmented', pd.Series('', index=raw.index)).str.lower().isin(['true','1','yes'])
    raw['reason'] = np.select([conflict,cross,known_aug],
                              ['conflicting_scribes','spans_archive_folders','documented_augmentation'],default='')
    rows = raw[raw.reason.eq('')].copy()
    redundant = rows.duplicated('family')
    raw.loc[rows.index[redundant], 'reason'] = 'other_copy_in_family'
    rows = rows[~redundant].copy()
    # The archive exposes no reliable slip/manuscript IDs. If future evidence
    # provides them, route that corpus through a source-separated protocol.
    rng = random.Random(seed)
    rows['split'] = rows.source_split
    for writer, block in rows.groupby('scribe_id', sort=True):
        available = block.index[block.source_split.eq('train')].tolist()
        n_test = block.source_split.eq('test').sum()
        if len(available) < 4 or n_test < 2:
            raw.loc[block.index, 'reason'] = 'insufficient_images_for_three_folds'
            continue
        rng.shuffle(available)
        size = min(len(available)-2, max(2, round(.2*len(available))))
        rows.loc[available[:size], 'split'] = 'val'
    rows = rows.loc[raw.reason.eq('')].drop(columns='reason')
    if rows.scribe_id.nunique() < 2 or set(rows.split) != {'train','val','test'}:
        raise ValueError('Too few distinct scribes or folds after isolation')
    if rows.groupby('family').split.nunique().max() != 1:
        raise ValueError('Cross-split candidate family')
    return rows, raw.loc[raw.reason.ne(''), ['image_id','scribe_id','reason','family']]


def positive_at(ids, rank):
    # Lexicographic unordered-pair unranking, without storing O(n²) candidates.
    n = len(ids)
    lo, hi = 0, n-1
    while lo + 1 < hi:
        i = (lo+hi)//2
        if i*(2*n-i-1)//2 <= rank:
            lo = i
        else:
            hi = i
    return ids[lo], ids[lo+1+rank-lo*(2*n-lo-1)//2]


def controlled_pairs(rows, budget, seed):
    rng = random.Random(seed)
    ids = {w:sorted(g.image_id) for w,g in rows.groupby('scribe_id')}
    positive = {(w,):len(v)*(len(v)-1)//2 for w,v in ids.items() if len(v)>1}
    negative = {(a,b):len(ids[a])*len(ids[b]) for a,b in itertools.combinations(ids,2)}
    half = min(budget//2, sum(positive.values()), sum(negative.values()))
    if half < 1:
        raise ValueError('Insufficient pairs')
    result = []
    for label, caps in [(1,positive),(0,negative)]:
        # Water-fill within capacity, balancing writers (positive) and unordered
        # writer combinations (negative). Small classes exhaust unique pairs.
        order = list(caps)
        rng.shuffle(order)
        quota = dict.fromkeys(order,0)
        left = half
        while left:
            for key in order:
                if quota[key] < caps[key] and left:
                    quota[key] += 1
                    left -= 1
        for key, size in quota.items():
            for r in rng.sample(range(caps[key]),size):
                if label:
                    a,b = positive_at(ids[key[0]],r)
                else:
                    b_values = ids[key[1]]
                    i,j = divmod(r,len(b_values))
                    a,b = ids[key[0]][i],b_values[j]
                result.append((*sorted([a,b]),label))
    rng.shuffle(result)
    return pairs_frame(result)


def natural_pairs(rows, budget, seed):
    # Simple random sample from all unordered archive-test image pairs.
    writers = rows.set_index('image_id').scribe_id.to_dict()
    ids = sorted(writers)
    n = len(ids)*(len(ids)-1)//2
    pairs = (positive_at(ids,r) for r in random.Random(seed).sample(range(n),min(n,budget)))
    return pairs_frame([(a,b,int(writers[a]==writers[b])) for a,b in pairs])


def pairs_frame(items):
    table = pd.DataFrame(items,columns=['image_a','image_b','label'])
    keys = [hashlib.sha256(json.dumps([a,b],ensure_ascii=False).encode()).hexdigest()[:24]
            for a,b in zip(table.image_a,table.image_b)]
    table.insert(0,'pair_id',keys)
    if not table.pair_id.is_unique or (table.image_a >= table.image_b).any():
        raise ValueError('Repeated pair or invalid endpoint order')
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',type=Path,default=Path('data/processed/metadata.parquet'))
    p.add_argument('--foreground-candidates', type=Path, help='Union all normalized-foreground candidate edges before splitting')
    p.add_argument('--output',type=Path,default=Path('splits/archive_pilot'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[42,123,2026])
    p.add_argument('--train-pairs',type=int,default=3000)
    p.add_argument('--val-pairs',type=int,default=1200)
    p.add_argument('--test-pairs',type=int,default=2400)
    args = p.parse_args()
    metadata = pd.read_parquet(args.metadata)
    edges = []
    if args.foreground_candidates:
        candidate_table = pd.read_csv(args.foreground_candidates, dtype=str)
        edges = list(zip(candidate_table.image_a,candidate_table.image_b))
    rows, dropped = split_images(metadata,args.seed,edges)
    args.output.mkdir(parents=True,exist_ok=True)
    rows.to_csv(args.output/'images.csv',index=False)
    dropped.to_csv(args.output/'excluded.csv',index=False)
    parts = {s:t for s,t in rows.groupby('split')}
    manifests = {'val':controlled_pairs(parts['val'],args.val_pairs,271),
                 'test_balanced':controlled_pairs(parts['test'],args.test_pairs,811),
                 'test_natural':natural_pairs(parts['test'],args.test_pairs,1279)}
    for seed in args.train_seeds:
        manifests[f'train_{seed}'] = controlled_pairs(parts['train'],args.train_pairs,seed)
    for name, table in manifests.items():
        table.to_csv(args.output/(name+'.csv'),index=False)
    counts = rows.groupby(['scribe_id','split']).size().unstack(fill_value=0)
    counts.to_csv(args.output/'counts.csv')
    files = sorted(args.output.glob('*.csv'))
    report = {'protocol':'archive_pilot','split_seed':args.seed,'train_seeds':args.train_seeds,
              'extra_candidate_edges':len(edges),'extra_candidate_sha256':hashlib.sha256(args.foreground_candidates.read_bytes()).hexdigest() if args.foreground_candidates else None,
              'val_seed':271,'test_balanced_seed':811,'test_natural_seed':1279,
              'metadata_sha256':hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
              'image_counts':rows.split.value_counts().to_dict(),'excluded':dropped.reason.value_counts().to_dict(),
              'pair_counts':{k:v.label.value_counts().to_dict() for k,v in manifests.items()},
              'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    (args.output/'protocol.json').write_text(json.dumps(report,indent=2)+'\n')
    print(counts.to_string())
    print(report['pair_counts'])


if __name__ == '__main__':
    main()
