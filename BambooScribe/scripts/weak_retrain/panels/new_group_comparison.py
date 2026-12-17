"""Recompute the shared seed-42 comparison from saved predictions only."""
import csv,sys
from pathlib import Path
from collections import Counter
R=Path(__file__).resolve().parent.parent
def read(name):
    with (R/name).open(encoding="utf-8-sig", newline="") as f:return list(csv.DictReader(f))
def met(d):return {r['image_id']:r for r in read(f'datasets/{d}/images.csv')}
test=read('datasets/merged/test.csv')
mm=met('merged')
assert len(test)==2400
ref=read('deliverables/cross_checks.csv')
data=[]
for d,name in [('mined','914'),('propagated','6749')]:
    m=met(d)
    groups={x['scribe_id'] for x in m.values() if x['split']=='train'}
    sl={x['slip_id'] for x in m.values() if x['split']!='test'}
    val={x['scribe_id'] for x in m.values() if x['split']=='val'}
    assert val<=groups and groups=={'Yin Zhi','Shi A','Shi B','Liang Chen'}
    assert all(m[x]['scribe_id']==mm[x]['scribe_id'] for x in m)
    levels=[]
    for r in test:
        a,b=[mm[r['image_'+k]] for k in 'ab']
        assert a['slip_id'] not in sl and b['slip_id'] not in sl and a['split']==b['split']=='test'
        assert int(r['label'])==int(a['scribe_id']==b['scribe_id'])
        levels.append(sum(x['scribe_id'] not in groups for x in (a,b)))
    print(name,Counter(levels))
    for tag,title in [('wang','Wang 孪生'),('mdr','MDR-Net K=1'),('fusion_16_lr','ArcFace 融合')]:
        scores=read(f'panels/{d}/{tag}_42_merged.csv')
        assert len(scores)==len(test)
        assert all(all(s[k]==v for k,v in r.items()) for r,s in zip(test,scores))
        for k,label in [(1,'至少一端组未见'),(2,'两端组均未见')]:
            rows=[s for lvl,s in zip(levels,scores) if lvl>=k]
            pos=[r for r in rows if r['label']=='1']
            neg=[r for r in rows if r['label']=='0']
            tp=sum(r['prediction']=='1' for r in pos)
            tn=sum(r['prediction']=='0' for r in neg)
            acc=(tp+tn)/len(rows)
            ba=(tp/len(pos)+tn/len(neg))/2
            if k==1:
                chk=next(x for x in ref if x['dataset']==d and x['model']==tag and x['scenario']=='new_groups' and x['panel']=='merged' and x['seed']=='42')
                assert len(rows)==int(chk['n'])==1870 and abs(acc-float(chk['acc']))<1.e-10 and abs(ba-float(chk['ba']))<1.e-10
            data.append([name,9800,42,title,label,len(rows),len(pos),len(neg),tp+tn,f'{acc:.2%}',f'{ba:.2%}',f'{tp/len(pos):.2%}',f'{tn/len(neg):.2%}'])
            print(*data[-1])
with (R/'deliverables'/'unseen-compare-seed42.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow('训练版本 测试版本 种子 模型 条件 字对数 正对数 负对数 正确数 准确率 平衡准确率 同组召回率 异组判对率'.split());w.writerows(data)
