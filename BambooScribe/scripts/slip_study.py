"""Exploratory slip attribution and label-free one-break scans on frozen DINOv2 features."""
import itertools
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from scipy.stats import false_discovery_control
from threadpoolctl import threadpool_limits
from bambooscribe.efe15k_features import load_images, checked

OUT=Path('reports/slip_study')
CACHE=Path('artifacts/slip_study')
RAW=Path('data/raw/chubs_pilot')
VIEWS=('binary','flat','paper')
N=4999


def describe(d):
    d=d.copy()
    d['num']=d.slip_id.str.split('-').str[-1].astype(int)
    d['glyph']=d.original_path.str.split('/').str[1]
    d['title']=d.original_path.str.split('_').str[1].str.split('-').str[1]
    return d


def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.8g')


def trace(d):
    # Only exact source-path intersections are linked to glyphs. No copying
    # from the assumed chapter author. Never infer unobserved labels here.
    source=RAW/'retrieval_review.csv'
    raw=pd.read_csv(source if source.exists() else OUT/'matched_768.csv')
    hits=raw[(raw.score>=.95)&(raw.gap>=.10)&raw.mutual.eq(1)]
    assert len(hits)==hits.chubs_path.nunique()==768
    h=hits.rename(columns={'scribe_id':'historical_group','chubs_path':'original_path'})
    sub=d[['image_id','original_path','slip_id','title','num','article','glyph','split']].merge(
        h[['original_path','historical_group','score','gap']],on='original_path',how='left',validate='1:1')
    save(sub.drop(columns='original_path'),'glyph_links')
    rows=[]
    for slip,part in sub.groupby('slip_id'):
        match=part.dropna(subset=['historical_group'])
        labs=sorted(match.historical_group.unique())
        kinds=match.glyph.nunique()
        status='conflict' if len(labs)>1 else ('repeated' if kinds>=2 else ('single_type' if len(labs) else 'unlinked'))
        rows.append(dict(slip_id=slip,article=part.article.iloc[0],title=part.title.iloc[0],num=part.num.iloc[0],
                         glyphs=len(part),hits=len(match),types=kinds,link_status=status,
                         group_candidate='|'.join(labs) if status=='repeated' else '',
                         evidence_ids=' '.join(match.image_id),expert_confirmed=False))
    table=pd.DataFrame(rows).sort_values(['article','num'])
    assert len(table)==592 and table.glyphs.sum()==15000
    save(table,'slip_links')
    print('links',table.groupby('link_status').agg({'slip_id':'size','hits':'sum','glyphs':'sum','article':'nunique'}))
    print('pairs',sum(math.comb(n,2) for n in table.query("link_status=='repeated'").groupby('article').size()))
    return table


def views(d):
    data={}
    for key in VIEWS:
        p=checked('features.npz') if key=='binary' else Path('artifacts/arc15k')/(key+'.npz')
        prefix='b_' if key=='binary' else ''
        with np.load(p) as z:
            assert np.array_equal(z['image_id'],d.image_id)
            data[key]=np.stack([z[prefix+'avg6'],z[prefix+'avg9']],axis=1)
    return data


def control(codes):
    df=[]; xs={v:[] for v in VIEWS}
    for code in codes:
        part=pd.read_csv(CACHE/(code+'.csv'),dtype=str)
        df.append(part)
        for key in VIEWS:
            with np.load(CACHE/f'{code}_{key}.npz') as z:
                assert np.array_equal(z['image_id'],part.image_id)
                xs[key].append(z['x'])
    d=describe(pd.concat(df,ignore_index=True))
    if '08D' in codes:
        assert d.slip_id.nunique()==70
        d['order']=np.where(d.article=='09A',d.num,43+np.where(d.num==14,1,np.where(d.num<14,d.num+1,d.num)))
        d['reference']=np.select([d.article.eq('09A')&(d.num<=41),d.article.eq('08D')&(d.num!=15)],
                                 ['A','B'],default='review')
    else:
        d['order']=d.num
        d['reference']='single-article control'
    return d,{v:np.concatenate(xs[v]) for v in VIEWS}


def normalized(raw):
    x=raw.astype('d')
    x-=x.mean(axis=0)
    x/=np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
    return x.reshape(len(x),-1)/np.sqrt(2)


def aggregate(d,x,ids,adjust=True):
    # Downweight lexical composition: subtract shrunken within-document character means.
    xi=normalized(x)
    if adjust:
        gi,u=pd.factorize(d.glyph)
        sums=np.zeros((len(u),xi.shape[1]))
        np.add.at(sums,gi,xi)
        xi=xi-sums[gi]/(np.bincount(gi)[gi,None]+3)
    ix=pd.Index(ids).get_indexer(d.slip_id)
    assert ix.min()>=0
    z=np.zeros((len(ids),xi.shape[1]))
    np.add.at(z,ix,xi)
    return z/np.bincount(ix)[:,None]


def orders(n,block,seed):
    rng=np.random.default_rng(seed)
    if block==1:
        return rng.random((N,n)).argsort(1)
    blocks=[np.arange(i,min(i+block,n)) for i in range(0,n,block)]
    if len(blocks)<=6:
        return np.stack([np.concatenate(x) for x in itertools.permutations(blocks)])
    perm=rng.random((N,len(blocks))).argsort(1)
    full=(perm[:,:,None]*block+np.arange(block)).reshape(N,-1)
    return full[full<n].reshape(N,n)


def curve(z,perm):
    # Between-segment sum of squares / total, all splits with >=4 slips on each side.
    n=len(z)
    v=z-z.mean(0)
    gram=v@v.T
    denom=np.trace(gram)
    cuts=np.arange(4,n-3)
    mult=n/(cuts*(n-cuts)*denom)
    def score(order):
        # Sum Gram matrix in the leading squares; O(b*n*n) memory with bounded batches.
        g=gram[order[:,:,None],order[:,None,:]]
        partial=(2*np.tril(g).sum(2)-g.diagonal(axis1=1,axis2=2)).cumsum(1)
        return partial[:,cuts-1]*mult
    obs=score(np.arange(n)[None])[0]
    null=np.concatenate([score(perm[i:i+96]).max(1) for i in range(0,len(perm),96)])
    count=int((null>=obs.max()-1e-10).sum())
    p=(count+1)/(len(perm)+1) if len(perm)==N else count/len(perm)
    return cuts,obs,p


def doc_scan(code,part,features,slips,scan,profiles,clusters,ctrl=False):
    ids=slips.slip_id.values
    n=len(ids)
    if n<8:return
    ord1=orders(n,1,2345+n)
    ord2=orders(n,2,8743+n)
    curves=[]
    for key in (*VIEWS,'unadjusted'):
        z=aggregate(part,features['binary' if key=='unadjusted' else key],ids,key!='unadjusted')
        cuts,s,p=curve(z,ord1)
        k=cuts[s.argmax()]
        block_p=curve(z,ord2)[-1] if key=='binary' else np.nan
        labels=AgglomerativeClustering(n_clusters=2,linkage='ward').fit_predict(z)
        labels^=labels[0]
        scan.append(dict(article=code,title=slips.title.iloc[0],view=key,eligible_slips=n,glyphs=len(part),
                         left=ids[k-1],right=ids[k],k=k,r2=s.max(),p=p,block_p=block_p,
                         cluster_ari=adjusted_rand_score(np.arange(n)<k,labels),adjacent_label_changes=int(np.sum(np.diff(labels)!=0))))
        for cut,v in zip(cuts,s):
            profiles.append(dict(article=code,view=key,k=cut,left=ids[cut-1],right=ids[cut],r2=v))
        for i,name in enumerate(ids):
            clusters.append(dict(article=code,view=key,slip_id=name,order=int(slips.order.iloc[i]),glyphs=slips.glyphs.iloc[i],
                                 cluster=labels[i],adjacent_distance=float(np.linalg.norm(z[i]-z[i-1])) if i else None))
        if ctrl:
            refs=slips.reference.values
            known=refs!='review'
            # Score every held-out slip against remaining core references.
            # Descriptive check only. Unsupervised centering uses all images.
            gaps=[]
            for i in range(n):
                da,db=[np.linalg.norm(z[i]-z[(refs==r)&(np.arange(n)!=i)].mean(0)) for r in ('A','B')]
                gaps.append(dict(slip_id=ids[i],view=key,ref=refs[i],dist_A=da,dist_B=db,closer='A' if da<db else 'B'))
            g=pd.DataFrame(gaps)
            print('control',key,'cluster ARI',adjusted_rand_score(refs[known],labels[known]),
                  'centroid hits',int((g.ref==g.closer).sum()),'/',int(known.sum()))
            save(g,'centers_'+key)
            a,b=np.triu_indices(n,k=1)
            keep=known[a]&known[b]
            a,b=a[keep],b[keep]
            pairs=pd.DataFrame(dict(slip_a=ids[a],slip_b=ids[b],same=(refs[a]==refs[b]).astype(int),
                                    same_cluster=(labels[a]==labels[b]).astype(int),distance=np.linalg.norm(z[a]-z[b],axis=1)))
            print('pairauc',roc_auc_score(pairs.same,-pairs.distance))
            save(pairs,'control_pairs_'+key)


def analyze(scope):
    scans=[]; profiles=[]; clusters=[]
    if scope=='main':
        data=describe(load_images())
        table=trace(data)
        data['order']=data.num
        features=views(data)
        batches=[(code,part,features) for code,part in data.groupby('article')]
    else:
        batches=[('joint',*control(['09A','08D']))]
        if (CACHE/'02A_flat.npz').exists():batches.append(('02A',*control(['02A'])))
    for code,part,features in batches:
        slips=part.groupby('slip_id').agg(title=('title','first'),num=('num','first'),order=('order','first'),glyphs=('glyph','size')).reset_index().sort_values('order')
        if scope=='control':
            slides=part[['image_id','article','title','num','slip_id','order','reference','glyph']]
            save(slides,'control_glyphs_'+code)
            slips=slips.merge(part[['slip_id','reference']].drop_duplicates(),on='slip_id',validate='1:1')
            save(slips,'control_slips_'+code)
        slips=slips[slips.glyphs>=8]
        part=part[part.slip_id.isin(slips.slip_id)]
        xs={k:v[part.index] for k,v in features.items()}
        doc_scan(code,part,xs,slips,scans,profiles,clusters,code=='joint')
    result=pd.DataFrame(scans)
    if scope=='main':
        result['q']=result.groupby('view').p.transform(lambda x:false_discovery_control(x.values))
        m=result[result['view']=='binary'].copy()
        m['block_q']=false_discovery_control(m.block_p)
        result.loc[m.index,'block_q']=m.block_q
        print(m.sort_values('p').round(4).to_string(index=False))
    else: print(result.round(4).to_string(index=False))
    save(result,scope+'_scan')
    save(pd.DataFrame(profiles),scope+'_curves')
    save(pd.DataFrame(clusters),scope+'_clusters')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('scope',choices=['main','control'])
    OUT.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        analyze(ap.parse_args().scope)
