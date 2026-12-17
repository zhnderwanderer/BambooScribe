"""Aggregate independently trained controls and audit the second Wang seed."""
from score_report import DS,ROOT,OUT,TAGS,read,prediction,results,calc,validation_threshold,prefix,load
from publish import NUM,NAME,table,pct
import pandas as pd
import numpy as np,hashlib,sys
NAMES={'arcface_cosine':'单头余弦 · 间隔 0.25','margin0_cosine':'单头余弦 · 间隔 0','fusion_16_svm':'融合 16 项 + SVM','efe_16_lr':'传统 16 项 + 逻辑回归'}
def main(partial=False):
    rows=[];wang=[]; folder=ROOT/'extra'
    exams={d:read(ROOT/'datasets'/d/'test.csv') for d in DS}
    def check(f,ref,t):
        u=read(f)
        assert u.pair_id.equals(ref.pair_id) and u.label.equals(ref.label),f
        pred=(u.score.values>=t).astype(int)
        assert np.array_equal(pred,u.prediction.values) and np.isfinite(u.score).all()
        return calc(u.label.values,u.score.values,pred)
    for branch in ['arc_only','fusion_svm']:
        sub=folder/branch
        frame=read(sub/'summary.csv')
        assert len(frame)==54 and not frame.duplicated(['dataset','model','panel','seed']).any()
        for r in frame.itertuples():
            d,m,s,p,t=r.dataset,r.model,r.seed,r.panel,r.threshold
            if branch=='arc_only':path=sub/d/m/str(s)/f'test_{p}.csv'
            else:path=sub/d/f'{m}_{s}_{p}.csv'
            vals=check(path,exams[p],t)
            assert np.isclose(vals['acc'],r.acc) and np.isclose(vals['auc'],r.auc)
            rows.append(dict(dataset=d,model=m,seed=s,panel=p,threshold=t,**vals))
    for d in DS:
        for s in (42,123):
            cfg=results(d,'wang',s)
            if not cfg:
                if not partial:raise RuntimeError('missing Wang results '+str((d,s)))
                continue
            th,epoch,epochs=cfg
            base=prefix(d,'wang',s)
            val=read(base/'val.csv')
            assert val.pair_id.equals(read(ROOT/'datasets'/d/'val.csv').pair_id)
            assert abs(validation_threshold(val.label.values,val.score.values)-th)<1.e-10
            meta=load(base/'metrics.json')
            for name,h in meta['files'].items():
                with (base/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
            for panel,key in [('mined','shared_test'),(d,'test')]:
                vals=check(base/(key+'.csv'),exams[panel],th)
                assert np.isclose(vals['acc'],meta[key]['accuracy'])
                if d=='mined' and key=='test':continue
                a=dict(dataset=d,model='wang',seed=s,panel=panel,threshold=th,**vals)
                rows.append(a);wang.append(dict(**a,best=epoch,trained=epochs))
    if not partial:assert len(rows)==118 and len(wang)==10
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'parallel.csv',index=False,encoding='utf-8-sig')
    t=frame.groupby(['model','dataset','panel']).acc.mean()
    rows=[]
    for m in NAMES:
        for d in DS:
            rows.append([NAMES[m]+' · '+NUM[d],*[pct(t[m,d,p]) for p in DS]])
    print(frame[frame.model!='wang'].groupby(['model','dataset','panel']).acc.mean().unstack().round(4))
    if partial:return
    more=table(['方法与训练版','文献例字测试','同简扩展测试','合并测试'],rows)
    ww=pd.DataFrame(wang)
    ww.to_csv(OUT/'wang_seeds.csv',index=False,encoding='utf-8-sig')
    w=ww.set_index(['dataset','seed','panel'])
    wr=[]
    for d in DS:
        wr.append([NUM[d],*[pct(w.loc[(d,s,'mined'),'acc']) for s in (42,123)],pct(t['wang',d,'mined']),*[pct(w.loc[(d,s,d),'acc']) for s in (42,123)]])
    wtab=table(['训练版','共享 · 42','共享 · 123','共享均值','各自 · 42','各自 · 123'],wr)
    html=f'''<section><h2>05　并行补充实验</h2>
<p>新增训练用于拆分投影、分类器和随机种子的影响。下表为三个种子的平均准确率。两种单头只比较归一化投影的余弦相似度，在相同初始化和训练顺序下更改角度间隔。后两种方法沿用本次训练折重选的 16 项特征，分别更换最终分类器。</p>
{more}<h3>Wang 孪生网络的第二次训练</h3>
<p>每种训练版增加一个随机种子 123。共享题固定使用文献例字的 2,400 对，各自测试使用对应版本的配对。主表保留种子 42，避免混用不同数量的随机种子。</p>{wtab}
<p><a href="parallel.csv">补充实验各项分数</a>　<a href="wang_seeds.csv">Wang 轮次与阈值</a></p></section>'''
    path=OUT/'index.html'
    doc=path.read_text(encoding='utf8')
    marker='<!--extra-begin-->'
    if marker in doc:doc=doc.split(marker)[0]+doc.split('<!--extra-end-->')[-1]
    anchor='<section id="files">'
    assert anchor in doc
    path.write_text(doc.replace(anchor,marker+html+'<!--extra-end-->'+anchor),encoding='utf8')
    print(ww[['dataset','seed','panel','best','trained','acc','auc']])
if __name__=='__main__':main('--partial' in sys.argv)
