"""Train a shared MobileNet encoder, lock it on validation, then score the fixed test pairs."""
import argparse
import hashlib
import io
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .experiment import digest, read_table
from .model import measure, validation_threshold
from .siamese_model import WangSiameseEncoder, contrastive_loss

BASE = Path('splits/archive_pilot')
CONFIG = Path('configs/siamese.json')
SVM_COHORT = Path('results/cohort_lock.json')
DEFAULT_OUTPUT = Path('results/siamese')


def load_json(path):
    return path.read_text(encoding='utf-8')


def write_json(path, obj):
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def save_checkpoint(path, payload):
    temp = path.with_suffix('.tmp.pt')
    torch.save(payload,temp)
    os.replace(temp,path)


def check_file(path, expected):
    if digest(path)!=expected:
        raise ValueError(f'File differs from the locked protocol: {path}')


def protocol():
    cohort = json.loads(load_json(SVM_COHORT))
    path = BASE/'protocol.json'
    check_file(path,cohort['protocol_sha256'])
    data = json.loads(load_json(path))
    check_file(BASE/'images.csv',data['sha256']['images.csv'])
    return data


class ImageFold:
    def __init__(self, manifest, split, device):
        table = manifest.loc[manifest.split.eq(split)].reset_index(drop=True)
        self.ids = pd.Index(table.image_id)
        if not self.ids.is_unique or len(table)==0:
            raise ValueError(f'Invalid image split: {split}')
        self.writers = table.scribe_id.to_numpy()
        images = np.empty((len(table),224,224,3),dtype=np.uint8)
        for i, row in enumerate(table.itertuples()):
            raw = Path(row.path).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row.sha256:
                raise ValueError(f'Image hash changed: {row.path}')
            with Image.open(io.BytesIO(raw)) as im:
                if im.size!=(224,224):
                    raise ValueError(f'Unexpected input dimensions: {row.path}')
                images[i]=np.asarray(im.convert('RGB'))
        self.data = torch.from_numpy(images).to(device)
        self.device = device

    def pixels(self, indices):
        nhwc = self.data[indices]
        return nhwc.permute(0,3,1,2).to(dtype=torch.float32).mul_(1/127.5).sub_(1)


def pair_data(fold,path,protocol_data):
    check_file(path,protocol_data['sha256'][path.name])
    df = read_table(path)
    a = fold.ids.get_indexer(df.image_a)
    b = fold.ids.get_indexer(df.image_b)
    if not df.label.isin(['0','1']).all() or min(a.min(),b.min())<0 or (a==b).any():
        raise ValueError(f'Invalid fold or labels: {path}')
    y=df.label.to_numpy(dtype=int)
    if (not np.array_equal(y,(fold.writers[a]==fold.writers[b]).astype(int))
            or not df.pair_id.is_unique or len(set(zip(np.minimum(a,b),np.maximum(a,b))))!=len(y)):
        raise ValueError(f'Inconsistent or repeated pairs: {path}')
    return df.assign(label=y), a, b, y


@torch.inference_mode()
def scores(model,fold,pairs):
    model.eval()
    embedding=[]
    for start in range(0,len(fold.ids),64):
        batch=fold.pixels(slice(start,start+64))
        embedding.append(model(batch).float().cpu().numpy())
    z=np.concatenate(embedding)
    _,a,b,_=pairs
    return -np.linalg.norm(z[a]-z[b],axis=1).astype(np.float64)


def save_predictions(path,pairs,score,threshold):
    table=pairs[0].copy()
    table['score']=score
    table['prediction']=(score>=threshold).astype(int)
    tmp=path.with_suffix('.tmp.parquet')
    table.to_parquet(tmp,index=False)
    tmp.replace(path)


def signature(seed,dev,config):
    here=Path(__file__).parent
    return dict(seed=seed, device=dev,torch=str(torch.__version__),config=config,
                code_sha256={p.name:digest(p) for p in [here/'siamese.py',here/'siamese_model.py']},
                svm_cohort_sha256=digest(SVM_COHORT),protocol_sha256=digest(BASE/'protocol.json'),
                config_sha256=digest(CONFIG),images_sha256=digest(BASE/'images.csv'),
                train_sha256=digest(BASE/f'train_{seed}.csv'),val_sha256=digest(BASE/'val.csv'))


def one_epoch(model,optimizer,fold,pairs,config,seed,epoch):
    _,a,b,y=pairs
    order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(y))
    torch.manual_seed(seed+1000*epoch)
    model.train()
    losses=[]
    start=time.monotonic()
    batch_size=config['batch_pairs']
    for offset in range(0,len(y),batch_size):
        take=order[offset:offset+batch_size]
        indices=np.concatenate([a[take],b[take]])
        idx=torch.from_numpy(indices).to(fold.device)
        target=torch.tensor(y[take],device=fold.device,dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=fold.device,dtype=torch.bfloat16,enabled=fold.device=='mps'):
            embeddings=model(fold.pixels(idx))
        left,right=embeddings.chunk(2)
        loss=contrastive_loss(left.float(),right.float(),target,margin=config['margin'])
        loss.backward()
        optimizer.step()
        losses.append(loss.detach()*len(target))
        if offset in (0,32*24,32*49,32*74):
            print(f'seed {seed} epoch {epoch} batch {offset//batch_size+1}: loss={loss.item():.5f}, elapsed={time.monotonic()-start:.1f}s',flush=True)
    value=torch.stack(losses).sum().item()/len(y)
    if not np.isfinite(value):
        raise FloatingPointError(f'Non-finite training loss at seed {seed}, epoch {epoch}')
    return value


def train_seed(output,seed,device,config,protocol_data,train,valid):
    dest=output/f'seed-{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    sig=signature(seed,device,config)
    sigfile=dest/'training_config.json'
    if sigfile.exists() and json.loads(load_json(sigfile))!=sig:
        raise ValueError(f'Existing run has a different training configuration: {sigfile}')
    write_json(sigfile,sig)
    lockfile=dest/'locked_run.json'
    if lockfile.exists():
        existing=json.loads(load_json(lockfile))
        check_file(dest/'best.pt',existing['checkpoint_sha256'])
        return
    train_pairs=pair_data(train,BASE/f'train_{seed}.csv',protocol_data)
    val_pairs=pair_data(valid,BASE/'val.csv',protocol_data)
    torch.manual_seed(seed)
    model=WangSiameseEncoder().to(device=device,memory_format=torch.channels_last)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],foreach=False)
    last=dest/'resume.pt'
    history=[]
    best=None
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        best=state['best']
        history=state['history']
    for epoch in range(len(history)+1,config['max_epochs']+1):
        if best and len(history)>=config['minimum_epochs'] and len(history)-best['epoch']>=config['patience']:
            break
        start=time.monotonic()
        loss=one_epoch(model,optimizer,train,train_pairs,config,seed,epoch)
        score=scores(model,valid,val_pairs)
        threshold=validation_threshold(val_pairs[3],score)
        metrics=measure(val_pairs[3],score,threshold)
        entry=dict(epoch=epoch,loss=loss,val_metrics=metrics,seconds=time.monotonic()-start)
        key=(metrics['balanced_accuracy'],metrics['auc'])
        if best is None or key>tuple(best['selection_key']):
            best=dict(epoch=epoch,threshold=threshold,selection_key=list(key),val_metrics=metrics)
            save_checkpoint(dest/'best.pt',{'model':model.state_dict(),'epoch':epoch})
            save_predictions(dest/'val_predictions.parquet',val_pairs,score,threshold)
        history.append(entry)
        save_checkpoint(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),history=history,best=best))
        write_json(dest/'history.json',history)
        print(f'seed {seed} epoch {epoch} val_BA={key[0]:.4f} val_AUC={key[1]:.4f} best_epoch={best["epoch"]}',flush=True)
    # Read best weights back; check the scores before writing the selection lock.
    checkpoint=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
    assert checkpoint['epoch']==best['epoch']
    model.load_state_dict(checkpoint['model'])
    replay=scores(model,valid,val_pairs)
    previous=pd.read_parquet(dest/'val_predictions.parquet')
    if not np.allclose(previous.score,replay,rtol=1e-5,atol=1e-6) or not np.array_equal(previous.prediction, replay>=best['threshold']):
        raise ValueError('Validation replay did not reproduce the selected checkpoint')
    write_json(lockfile,dict(**sig,**best,epochs_trained=len(history),number_parameters=sum(p.numel() for p in model.parameters()),
               platform=platform.platform(),checkpoint_sha256=digest(dest/'best.pt'),
               val_predictions_sha256=digest(dest/'val_predictions.parquet'),history_sha256=digest(dest/'history.json')))
    last.unlink(missing_ok=True)


def run_train(output,device,config,protocol_data):
    manifest=read_table(BASE/'images.csv')
    train=ImageFold(manifest,'train',device)
    valid=ImageFold(manifest,'val',device)
    for seed in config['seeds']:
        train_seed(output,seed,device,config,protocol_data,train,valid)
    write_json(output/'cohort_lock.json',dict(config_sha256=digest(CONFIG),protocol_sha256=digest(BASE/'protocol.json'),
               svm_cohort_sha256=digest(SVM_COHORT),test_sha256=protocol_data['sha256']['test_balanced.csv'],
               locks={str(s):digest(output/f'seed-{s}'/'locked_run.json') for s in config['seeds']}))


def run_test(output,device,config,protocol_data):
    lock=json.loads(load_json(output/'cohort_lock.json'))
    check_file(CONFIG,lock['config_sha256'])
    check_file(SVM_COHORT,lock['svm_cohort_sha256'])
    check_file(BASE/'protocol.json',lock['protocol_sha256'])
    test_path=Path(config['test_manifest'])
    check_file(test_path,lock['test_sha256'])
    for s in config['seeds']:
        check_file(output/f'seed-{s}'/'locked_run.json',lock['locks'][str(s)])
    fold=ImageFold(read_table(BASE/'images.csv'),'test',device)
    pairs=pair_data(fold,test_path,protocol_data)
    for seed in config['seeds']:
        dest=output/f'seed-{seed}'
        fit=json.loads(load_json(dest/'locked_run.json'))
        check_file(dest/'best.pt',fit['checkpoint_sha256'])
        check_file(Path(__file__).with_name('siamese_model.py'),fit['code_sha256']['siamese_model.py'])
        model=WangSiameseEncoder().to(device=device,memory_format=torch.channels_last)
        model.load_state_dict(torch.load(dest/'best.pt',map_location='cpu',weights_only=True)['model'])
        score=scores(model,fold,pairs)
        save_predictions(dest/'test_predictions.parquet',pairs,score,fit['threshold'])
        write_json(dest/'test_metrics.json',dict(**measure(pairs[3],score,fit['threshold']),seed=seed,
                   test_sha256=digest(test_path),fit_lock_sha256=digest(dest/'locked_run.json'),
                   predictions_sha256=digest(dest/'test_predictions.parquet')))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','test'])
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--device',choices=['cpu','mps','cuda'],default='mps' if torch.backends.mps.is_available() else 'cpu')
    args=p.parse_args()
    torch.set_num_threads(3)
    config=json.loads(load_json(CONFIG))
    (run_train if args.action=='train' else run_test)(args.output,args.device,config,protocol())


if __name__=='__main__':
    main()
