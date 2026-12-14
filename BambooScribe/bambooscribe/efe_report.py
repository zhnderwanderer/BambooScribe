"""Read frozen EFE, historical SVM, and Siamese outcomes and compare identical pairs."""
from pathlib import Path

import numpy as np
import pandas as pd

from .efe_design import CONFIG, OUTPUT, ROUTES, SEEDS, read
from .evolutionary_features import TOKEN
from .experiment import digest, read_table
from .model import measure
from .siamese_compare import paired_bootstrap, same_hash, verified_predictions

OUT = Path("reports/efe")
LOCK = OUTPUT/"locked_runs.json"
OLD_LOCK = Path("results/cohort_lock.json")
NET = Path("results/siamese")
PHASES = ("val","test_balanced","test_natural")
ARMS = ("raw","manual","random","oneshot","evolution","raw_kissme","evolution_kissme")
METRICS = ("auc","balanced_accuracy","accuracy","f1","far","frr","eer")
COSTS = ("fit_seconds","score_seconds","model_bytes")
ARM_NAME = {"raw":"基础成对特征","manual":"人工固定组合","random":"等预算随机搜索",
            "oneshot":"无反馈 Codex","evolution":"反馈进化搜索","raw_kissme":"基础特征 + KISSME",
            "evolution_kissme":"进化特征 + KISSME","previous":"此前锁定的 SVM","siamese":"重训孪生网络"}
ROUTE_NAME = {"classic":"纯传统","fusion":"传统 + DINOv2","shared":"共享对照"}


def add_result(rows, predictions, pairs, route, arm, seed, phase, path, threshold, reference,
               fit_seconds, score_seconds, model_bytes):
    scores, decisions = verified_predictions(path, pairs, threshold)
    stats = measure(pairs.label.to_numpy(dtype=int), scores, threshold)
    for key in ("threshold", "n", "positives", "negatives", *METRICS):
        if not np.isclose(stats[key], reference[key], rtol=0, atol=1e-7):
            raise ValueError(f"Recomputed {key} differs for {path}")
    rows.append(dict(route=route,arm=arm,seed=seed,phase=phase,**stats,fit_seconds=fit_seconds,
                     score_seconds=score_seconds,model_bytes=model_bytes,predictions_sha256=digest(path)))
    predictions[route,arm,seed,phase] = (scores,decisions)


def read_efe(rows, predictions, manifests, lock):
    expected = {(r,a,s) for r in ROUTES for a in ARMS for s in SEEDS}
    for name,expected_hash in lock["inputs"].items():
        same_hash(name,expected_hash)
    tests = {}
    for phase in PHASES[1:]:
        log = read(OUTPUT/phase/"metrics.json")
        same_hash(LOCK,log["lock_sha256"])
        if log["test_sha256"] != lock["test_manifests"][phase]:
            raise ValueError(f"Different {phase} manifest recorded")
        runs = {(r["route"],r["arm"],int(r["seed"])):r for r in log["runs"]}
        if set(runs)!=expected or len(log["runs"])!=len(expected):
            raise ValueError(f"Unexpected {phase} model roster")
        tests[phase] = runs
    for route,arm,seed in sorted(expected):
        item = lock["routes"][route][arm][str(seed)]
        folder = OUTPUT/"models"/route/arm/f"seed-{seed}"
        for name,expected_hash in item["sha256"].items():
            same_hash(name,expected_hash)
        model_bytes = (folder/"model.joblib").stat().st_size
        if model_bytes!=item["bytes"]:
            raise ValueError(f"Changed model size in {folder}")
        for phase in PHASES:
            if phase=="val":
                path, ref, seconds = folder/"validation.parquet",item["validation"],item["validation_seconds"]
            else:
                ref=tests[phase][route,arm,seed]
                path=OUTPUT/phase/f"{route}_{arm}_{seed}.parquet"
                same_hash(path,ref["predictions_sha256"])
                seconds=ref["score_seconds"]
            add_result(rows,predictions,manifests[phase],route,arm,seed,phase,path,
                       item["threshold"],ref,item["fit_seconds"],seconds,model_bytes)


def read_previous(rows, predictions, manifests, old, protocol):
    for route in ROUTES:
        selected=old["selected"]["classic" if route=="classic" else "frozen"]
        candidate=old["candidates"][selected]
        name=candidate["model"]
        for seed in SEEDS:
            folder=Path(candidate["directory"])/f"seed-{seed}"
            lock=folder/"locked_runs.json"
            same_hash(lock,old["fit_lock_sha256"][str(lock)])
            fit=read(lock)
            same_hash(protocol/f"train_{seed}.csv",fit["train_pairs_sha256"])
            same_hash(protocol/"val.csv",fit["val_pairs_sha256"])
            entry=fit["models"][name]
            same_hash(folder/name/"model.joblib",entry["model_sha256"])
            for phase in PHASES:
                if phase=="val":
                    path, ref, seconds = folder/name/"val_predictions.parquet",entry["validation"],entry["val_score_seconds"]
                else:
                    test=read(folder/phase/"metrics.json")
                    same_hash(lock,test["validation_lock_sha256"])
                    same_hash(protocol/(phase+".csv"),test["test_pairs_sha256"])
                    path, ref = folder/phase/(name+"_predictions.parquet"),test["models"][name]
                    seconds=ref["score_seconds"]
                add_result(rows,predictions,manifests[phase],route,"previous",seed,phase,path,
                           entry["validation"]["threshold"],ref,entry["fit_select_seconds"],seconds,entry["model_bytes"])


def read_siamese(rows,predictions,manifests,protocol):
    cohort=read(NET/"cohort_lock.json")
    same_hash(OLD_LOCK,cohort["svm_cohort_sha256"])
    same_hash(protocol/"protocol.json",cohort["protocol_sha256"])
    same_hash(protocol/"test_balanced.csv",cohort["test_sha256"])
    comparison=pd.read_csv("reports/siamese_comparison/metrics.csv")
    comparison=comparison.loc[comparison.model.eq("siamese")].set_index(["part","seed"])
    for seed in SEEDS:
        folder=NET/f"seed-{seed}"
        lock=folder/"locked_run.json"
        fit=read(lock)
        same_hash(lock,cohort["locks"][str(seed)])
        same_hash(folder/"best.pt",fit["checkpoint_sha256"])
        same_hash(folder/"history.json",fit["history_sha256"])
        same_hash(protocol/f"train_{seed}.csv",fit["train_sha256"])
        same_hash(protocol/"val.csv",fit["val_sha256"])
        seconds=sum(e["seconds"] for e in read(folder/"history.json"))
        for phase in ("val","test_balanced"):
            if phase=="val":
                path=folder/"val_predictions.parquet"
                same_hash(path,fit["val_predictions_sha256"])
                ref=fit["val_metrics"]
            else:
                path=folder/"test_predictions.parquet"
                ref=read(folder/"test_metrics.json")
                same_hash(path,ref["predictions_sha256"])
                same_hash(lock,ref["fit_lock_sha256"])
                same_hash(protocol/"test_balanced.csv",ref["test_sha256"])
            add_result(rows,predictions,manifests[phase],"shared","siamese",seed,phase,path,
                       fit["threshold"],ref,seconds,np.nan,(folder/"best.pt").stat().st_size)
            earlier=comparison.loc[("validation" if phase=="val" else "test",seed)]
            for metric in METRICS:
                if not np.isclose(ref[metric],earlier[metric],rtol=0,atol=1e-7):
                    raise ValueError("The Siamese comparison reports different metrics")


def summarize(rows):
    raw=pd.DataFrame(rows).sort_values(["phase","route","arm","seed"])
    grouped=raw.groupby(["phase","route","arm"])[[*METRICS,*COSTS]].agg(["mean","std"])
    grouped.columns=["_".join(name) for name in grouped.columns]
    return raw,grouped


def changes(summary):
    result=[]
    for route in ROUTES:
        comparisons=[(arm,"raw") for arm in ARMS if arm!="raw"]
        comparisons.extend([("evolution","random"),("evolution","oneshot"),("evolution","manual"),
                            ("evolution_kissme","raw_kissme"),("evolution_kissme","previous")])
        for phase in PHASES:
            for arm,ref in comparisons:
                a=summary.loc[phase,route,arm]
                b=summary.loc[phase,route,ref]
                result.append(dict(route=route,phase=phase,arm=arm,reference=ref,
                                   **{k:a[k+"_mean"]-b[k+"_mean"] for k in METRICS}))
    return pd.DataFrame(result)


def intervals(summary, predictions, images, pairs):
    blocks=[]
    for route in ROUTES:
        references=[(route,"raw_kissme"),("classic","previous"),("shared","siamese")]
        if route=="fusion":
            references.append(("fusion","previous"))
        target=summary.loc["test_balanced",route,"evolution_kissme"]
        for base_route,base_arm in references:
            # The helper's internal roles denote minuend and subtrahend.
            entries={}
            for s in SEEDS:
                entries["siamese",s]=predictions[route,"evolution_kissme",s,"test_balanced"]
                entries["svm",s]=predictions[base_route,base_arm,s,"test_balanced"]
            frame=paired_bootstrap(images,pairs,entries)
            ref=summary.loc["test_balanced",base_route,base_arm]
            for row in frame.itertuples(index=False):
                key=row.metric+"_mean"
                if not np.isclose(row.difference,target[key]-ref[key],atol=1e-9):
                    raise ValueError("Paired point estimate differs from mean of per-seed differences")
            blocks.append(frame.assign(route=route,arm="evolution_kissme",reference_route=base_route,
                                       reference_arm=base_arm,bootstrap_seed=34501))
    return pd.concat(blocks,ignore_index=True)


def describe(token):
    simple={
        "hog_cosine":"整图 HOG 余弦距离","hog_orientation_hellinger":"整图方向分布差",
        "hog_block_hellinger_mean":"49 个 HOG 块的平均 Hellinger 距离",
        "hog_block_hellinger_q75":"49 个 HOG 块距离的上四分位数",
        "hog_block_chi2_mean":"HOG 块平均卡方距离","hog_block_intersection_loss":"HOG 块直方图不重合量",
        "hog_center_hellinger":"中心九个 HOG 块的平均距离","hog_outer_hellinger":"外围四十个 HOG 块的平均距离",
        "ink_fraction_abs":"墨迹面积占比差","skeleton_length_rel":"骨架长度相对差",
        "endpoint_rate_abs":"骨架端点比例差","junction_rate_abs":"骨架交点比例差",
        "component_count_rel":"连通域数量相对差","largest_component_abs":"最大连通域占比差",
        "width_mean_rel":"平均笔宽相对差","width_mean_min":"两幅图中较细的平均笔宽（有界尺度）",
        "width_mean_max":"两幅图中较粗的平均笔宽（有界尺度）","width_q10_rel":"笔宽第 10 百分位相对差",
        "width_median_rel":"笔宽中位数相对差","width_q90_rel":"笔宽第 90 百分位相对差",
        "width_iqr_rel":"笔宽四分位距相对差","width_quantiles_rel_mean":"五个笔宽分位数的平均相对差",
        "dinov2_cosine":"冻结 DINOv2 向量的余弦距离","dinov2_l2_rel":"冻结 DINOv2 向量的相对欧氏距离",
    }
    for side,stat in (("direction","方向"),("turn","转角")):
        for op,kind in (("hellinger","Hellinger 距离"),("chi2","卡方距离")):
            simple[f"contour_{side}_{op}"]="轮廓"+stat+"分布的"+kind
    for rad,prefix in (("fine","细尺度"),("coarse","粗尺度")):
        for suffix,name in (("hellinger_mean","平均 Hellinger 距离"),("hellinger_q75","Hellinger 距离的上四分位数"),
                            ("chi2_mean","平均卡方距离"),("intersection_loss","平均直方图不重合量")):
            simple[f"lbp_{rad}_{suffix}"]=prefix+" LBP 四个象限的"+name
    if token in simple:
        return simple[token]
    parsed=TOKEN.fullmatch(token)
    if not parsed:
        raise ValueError(f"Unrecognized archived program token {token}")
    op,x,y=parsed.groups()
    if y is None:
        return f"对「{simple[x]}」取"+{"sq":"平方","sqrt":"平方根"}[op]
    return f"「{simple[x]}」与「{simple[y]}」的"+{"mul":"乘积","mean":"均值","rel":"相对差","gap":"绝对差"}[op]


def program_rows(winners):
    result=[]
    for route in ROUTES:
        for arm in ("evolution","oneshot","random"):
            spec=winners[route][arm]
            for i,token in enumerate(spec["program"],1):
                result.append(dict(route=route,arm=arm,program_id=spec["id"],position=i,
                                   token=token,meaning=describe(token)))
    return pd.DataFrame(result)


def pct(x):
    return f"{100*x:.2f}%"


def ptdiff(x):
    return f"{100*x:+.2f}"


def render(summary,delta,boot,programs,lock,old,config,manifests):
    balanced=summary.loc["test_balanced"]
    def v(route,arm,metric):
        return balanced.loc[(route,arm),metric+"_mean"]
    text=["# 成对特征进化搜索与 SVM 的同协议比较",""]
    for route in ROUTES:
        chosen=lock["selected"][route]["arm"]
        value=v(route,chosen,"balanced_accuracy")
        reference=old["selected"]["classic" if route=="classic" else "frozen"]
        choice=f"此前的 `{reference}`" if chosen=="previous" else ARM_NAME[chosen]
        text.append(f"**{ROUTE_NAME[route]}路线**按外层验证结果选择了{choice}。在同一批均衡测试对上，"
                    f"三种子平均平衡准确率为 **{pct(value)}**，AUC 为 **{v(route,chosen,'auc'):.4f}**。")
        text.append("")
    text.extend([
        f"每条路线的随机搜索、无反馈 Codex 和反馈进化各提交 {config['search_budget_per_route_and_arm']} 个候选。"
        f"搜索仅使用训练图像内的 {config['inner_folds']} 个折，每折使用 {config['inner_train_pairs']:,} 个训练对和 "
        f"{config['inner_validation_pairs']:,} 个评估对。下游为固定的 RBF-SVM。外层训练完成后，各种子的判同阈值均选自"
        f"独立的 {len(manifests['val']):,} 个验证对，再冻结所有模型和阈值。[内层胜者](../../results/efe/inner_winners.json) · "
        "[外层锁定记录](../../results/efe/locked_runs.json)","",
        "[等预算候选搜索曲线](search_curves.png) · [特征搜索与推理流程图](feature_search_workflow.png) · [验证冠军、旧 SVM 与孪生网络的逐种子 ROC 和差值](selected_comparison.md)","",
        "新增 EFE 的锁定早于本批新预测。设计这次扩展时，团队已经知道此前 SVM 在同一测试集的表现，"
        "因此这里的结论属于固定历史数据上的回顾性配对比较。篇目、原简和字符身份的独立性仍无法核实。"
        "[数据与归属审计](../data_audit.md)","",
        "## 等预算比较与固定消融","",
        "表中 BA 为平衡准确率。均衡测试列的 ± 为三个训练配对种子的样本标准差。"
        "自然抽样 BA 来自同一批测试图像中的另一份随机图像对清单。","",
        "| 路线 | 程序及度量 | 验证 BA | 均衡测试 BA | 均衡测试 AUC | 自然抽样 BA | 相对基础测试 BA（百分点） |",
        "|---|---|---:|---:|---:|---:|---:|"])
    for route in ROUTES:
        for arm in (*ARMS,"previous"):
            b=balanced.loc[route,arm]
            rel=v(route,arm,"balanced_accuracy")-v(route,"raw","balanced_accuracy")
            text.append(f"| {ROUTE_NAME[route]} | {ARM_NAME[arm]} | {pct(summary.loc[('val',route,arm),'balanced_accuracy_mean'])} | "
                        f"{pct(b.balanced_accuracy_mean)} ± {pct(b.balanced_accuracy_std)} | {b.auc_mean:.4f} | "
                        f"{pct(summary.loc[('test_natural',route,arm),'balanced_accuracy_mean'])} | {ptdiff(rel)} |")
    net=balanced.loc["shared","siamese"]
    text.extend(["",f"重训孪生网络在均衡测试上的 BA 为 {pct(net.balanced_accuracy_mean)}，AUC 为 {net.auc_mean:.4f}。"
                 "它只参加预先固定的均衡测试。两份测试的逐种子 ACC、F1、FAR、FRR、EER、阈值、模型体积和计时均可在原表查阅。"
                 "[逐种子结果](comparison_by_seed.csv) · [聚合结果](comparison_summary.csv) · "
                 "[基础与搜索对照差值](comparison_deltas.csv) · [孪生网络对照](../siamese_comparison/report.md)",""])
    for route in ROUTES:
        rows=delta.query("route==@route and phase=='test_balanced' and arm=='evolution'").set_index("reference")
        text.append(f"在{ROUTE_NAME[route]}路线上，反馈进化相对等预算随机搜索的测试 BA 差为 "
                    f"{ptdiff(rows.loc['random','balanced_accuracy'])} 个百分点、AUC 差为 {rows.loc['random','auc']:+.4f}。"
                    f"相对无反馈 Codex，两项差值分别为 {ptdiff(rows.loc['oneshot','balanced_accuracy'])} 个百分点和 "
                    f"{rows.loc['oneshot','auc']:+.4f}。")
        text.append("")
    text.extend(["## 在相同测试图像上估计差值","",
        "差值方向为「进化特征 + KISSME」减所列参照。区间来自均衡测试中的 2,000 次配对 bootstrap，"
        "在每个书手内重采样图像，对涉及两端图像的同一对赋权，再对三种子求均值。"
        "该区间描述已观察图像端点的波动。","",
        "| 目标路线 | 参照 | BA 差及 95% 区间（百分点） | AUC 差及 95% 区间 |",
        "|---|---|---:|---:|"])
    for (route,rr,arm),g in boot.groupby(["route","reference_route","reference_arm"],sort=False):
        q=g.set_index("metric")
        ba,auc=q.loc["balanced_accuracy"],q.loc["auc"]
        text.append(f"| {ROUTE_NAME[route]} | {ROUTE_NAME[rr]} · {ARM_NAME[arm]} | "
                    f"{ptdiff(ba.difference)} [{ptdiff(ba.lower)}, {ptdiff(ba.upper)}] | "
                    f"{auc.difference:+.4f} [{auc.lower:+.4f}, {auc.upper:+.4f}] |")
    text.extend(["","[含 ACC 的全套配对差值与抽样次数](comparison_paired_intervals.csv)","",
                 "## 进化程序与计算成本","",
                 "以下是两条路线各自内层胜出程序中的前几项。每项都使用同一图像对的数值描述，调换左右图像后取值相同。"
                 "模型可以同时使用多个表达式，本次比较未识别单个表达式对最终分数的因果贡献。",""])
    for route in ROUTES:
        subset=programs.query("route==@route and arm=='evolution'")
        text.append(f"**{ROUTE_NAME[route]}路线**，内层程序 `{subset.program_id.iloc[0]}`，共 {len(subset)} 项。")
        text.append("")
        for r in subset.head(3).itertuples(index=False):
            text.append(f"- `{r.token}` 表示{r.meaning}。")
        text.append("")
    text.extend(["[内层胜者全部表达式及含义](comparison_programs.csv)","",
                 "| 路线 | 均衡测试参照 | 三种子平均拟合时间（秒） | 每种子模型大小（MiB） | 整份测试评分（秒） |",
                 "|---|---|---:|---:|---:|"])
    for route in ROUTES:
        for arm in ("raw","evolution","raw_kissme","evolution_kissme","previous"):
            r=balanced.loc[route,arm]
            text.append(f"| {ROUTE_NAME[route]} | {ARM_NAME[arm]} | {r.fit_seconds_mean:.2f} | "
                        f"{r.model_bytes_mean/2**20:.2f} | {r.score_seconds_mean:.2f} |")
    text.extend(["",f"孪生网络各次训练与逐轮验证合计平均 {net.fit_seconds_mean:.1f} 秒，最佳检查点平均 "
                 f"{net.model_bytes_mean/2**20:.2f} MiB。SVM 表中的拟合以已缓存图像特征为起点，"
                 "不包含前期候选搜索。旧 SVM 的时间还含验证选参。耗时取决于设备及当时负载。","",
                 "Taga 等使用 LLM 和验证反馈改写结构化特征程序。本项目把反馈限制在训练区内折，"
                 "用受限的数值表达式变换图像对，再交给 SVM 分类。推理仅需固定的特征程序和模型。"
                 "[原论文](https://arxiv.org/abs/2607.01548) · [作者代码](https://github.com/egetaga/EFE) · "
                 "[迁移与来源核对](../efe_sources.md)",""])
    return "\n".join(text)


def main():
    lock,old=read(LOCK),read(OLD_LOCK)
    protocol=Path(old["protocol"])
    same_hash(protocol/"protocol.json",old["protocol_sha256"])
    manifests={p:read_table(protocol/(p+".csv")) for p in PHASES}
    for phase in PHASES[1:]:
        same_hash(protocol/(phase+".csv"),lock["test_manifests"][phase])
        same_hash(protocol/(phase+".csv"),old["test_sha256"][phase])
    rows,predictions=[],{}
    read_efe(rows,predictions,manifests,lock)
    read_previous(rows,predictions,manifests,old,protocol)
    read_siamese(rows,predictions,manifests,protocol)
    raw,summary=summarize(rows)
    delta=changes(summary)
    images=read_table(protocol/"images.csv")
    boot=intervals(summary,predictions,images,manifests["test_balanced"])
    programs=program_rows(read(OUTPUT/"inner_winners.json"))
    report=render(summary,delta,boot,programs,lock,old,read(CONFIG),manifests)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,frame in (("by_seed",raw),("summary",summary.reset_index()),("deltas",delta),
                       ("paired_intervals",boot),("programs",programs)):
        frame.to_csv(OUT/f"comparison_{name}.csv",index=False)
    (OUT/"comparison.md").write_text(report,encoding="utf-8")
    print(f"Verified {len(raw)} split/route/seed outcomes and {len(boot)} paired metric intervals.")


if __name__=="__main__":
    main()
