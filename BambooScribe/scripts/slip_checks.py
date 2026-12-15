"""Post hoc follow-up on two leads and a short manuscript. No label changes."""
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.slip_study import OUT,save,control,doc_scan,orders,curve,aggregate

def impact():
    df=pd.read_csv('reports/arc15k/decisions.csv')
    labels=pd.read_csv(OUT/'glyph_links.csv').set_index('image_id')
    votes=df[[f'mix_25_fusion_efe16_lr_{seed}' for seed in (42,123,2026)]].to_numpy()
    y=df.label.values[:,None]
    ok=votes==y
    assert ok.sum(0).tolist()==[2262,2266,2256]
    df=df[['pair_id','image_a','image_b','label']].copy()
    for side in ['a','b']:
        for key in ('article','num','slip_id'):
            df[key+'_'+side]=df['image_'+side].map(labels[key])
    assert df.notna().all().all()
    df['same_votes']=votes.sum(1)
    df['flag']=''
    s=pd.read_csv(OUT/'main_scan.csv').query("view=='binary' and q<0.05")
    same=df.article_a==df.article_b
    assert same.sum()==886 and not (same & df.label.eq(0)).any()
    for row in s.itertuples():
        k=int(row.left.split('-')[1]); mask=same&df.article_a.eq(row.article)&((df.num_a<=k)!=(df.num_b<=k))
        df.loc[mask,'flag']='two_tests' if row.block_q<.05 else 'single_only'
        print(row.title,mask.sum(),votes[mask].sum(0))
    save(df,'test_review')
    rows=[]
    for group,mask in [('main',df.flag.eq('two_tests')),('broad',df.flag.ne(''))]:
        rows.append(dict(group=group,flagged=mask.sum(),original=ok.mean(),exclude=ok[~mask].mean(),flip=(ok^mask.values[:,None]).mean(),
                         same_votes=int(votes[mask].sum()),total_votes=int(mask.sum()*3)))
    print(rows)
    save(pd.DataFrame(rows),'sensitivity')

def more():
    scans=[]; profiles=[]; clusters=[]; checks=[]
    for code in ['07D','05E','03D']:
        d,x=control([code])
        slips=d.groupby('slip_id').agg(title=('title','first'),order=('num','first'),glyphs=('glyph','size')).reset_index().sort_values('order')
        for minimum in [4,8,12]:
            s=slips[slips.glyphs>=minimum]
            ids=s.slip_id.to_numpy()
            part=d[d.slip_id.isin(ids)]
            xx={key:v[part.index] for key,v in x.items()}
            if minimum==8:
                doc_scan(code,part,xx,s,scans,profiles,clusters)
            z=aggregate(part,xx['binary'],ids)
            cuts,obs,p=curve(z,orders(len(s),2,8743+len(s)))
            k=cuts[obs.argmax()]
            checks.append(dict(article=code,minimum=minimum,n_slips=len(s),n_images=len(part),left=ids[k-1],right=ids[k],block_p=p))
    print(pd.DataFrame(scans).round(4).to_string(index=False))
    print(pd.DataFrame(checks))
    save(pd.DataFrame(scans),'expanded_scan')
    save(pd.DataFrame(profiles),'expanded_curves')
    save(pd.DataFrame(checks),'expanded_thresholds')


def same_hand_control():
    from scripts.slip_study import describe, load_images, views
    d=describe(load_images())
    x=views(d)
    part=d[d.article.isin(['04A','06F'])].copy()
    part['order']=np.where(part.article=='04A',part.num,part.num+63)
    slips=part.groupby('slip_id').agg(title=('title','first'),order=('order','first'),glyphs=('glyph','size')).reset_index().sort_values('order')
    s=slips[slips.glyphs>=8]
    part=part[part.slip_id.isin(s.slip_id)]
    xx={key:v[part.index] for key,v in x.items()}
    scans=[]; profiles=[]; clusters=[]
    doc_scan('same',part,xx,s,scans,profiles,clusters)
    print(pd.DataFrame(scans).round(4).to_string(index=False))
    save(pd.DataFrame(scans),'same_scan')
    save(pd.DataFrame(profiles),'same_curves')
    save(pd.DataFrame(clusters),'same_clusters')

if __name__=='__main__':
    with threadpool_limits(limits=1):
        impact()
        more()
        same_hand_control()
