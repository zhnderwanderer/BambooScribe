"""Generate the final figures and tables from a completed validation lock and fixed tests."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_curve

COLORS = ["#12645a", "#3f65a1", "#b8542c", "#8b5c92", "#77843a", "#75482d", "#5c6671"]
METRICS = ["auc", "balanced_accuracy", "accuracy", "f1", "far", "frr", "eer"]
PHASES = ["test_balanced", "test_natural"]
LABELS = {
    "B0_majority": "多数类", "B1_hog_euclidean": "HOG 欧氏距离", "B1_hog_cos": "HOG 余弦距离",
    "B2_hog_svm": "HOG + SVM", "B3_classic_svm": "传统特征 + SVM",
    "B4_classic_logistic": "传统特征 + 逻辑回归", "M2_kissme_distance": "KISSME 距离",
    "E2_classic_kissme_svm": "传统特征 + KISSME + SVM", "B8_background_svm": "背景 + SVM",
    "resnet50_svm": "ResNet-50 + SVM", "dinov2_svm": "DINOv2 + SVM",
    "fusion_resnet50_svm": "传统 + ResNet-50 + SVM", "fusion_dinov2_svm": "传统 + DINOv2 + SVM",
    "hard25": "KISSME-SVM · 难对目标 25%", "hard50": "KISSME-SVM · 难对目标 50%",
}
WRITERS = {"Bao Xun":"保训","Bie Gua":"别卦","Cheng Wu":"程寤","Chu Ju":"楚居",
           "Feng Xu Zhi Ming":"封许之命","Guan Zhong":"管仲","Huang Men":"皇门","Liang Chen":"良臣",
           "Ming Xun":"命训","Shi Fa":"筮法","Yin Zhi":"尹至"}
BUDGET_MODEL = "E2_classic_kissme_svm"
SEED_FOR_EXAMPLES = 42


def json_at(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def chinese_style():
    families = {f.name for f in font_manager.fontManager.ttflist}
    names = ["Hiragino Sans GB", "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    found = [name for name in names if name in families]
    if not found:
        raise RuntimeError("绘图需要中文字体，请安装 Noto Sans CJK SC。")
    plt.rcParams.update({"font.family": found + ["DejaVu Sans"], "font.size": 10, "axes.titlelocation":"left",
                         "axes.titleweight": "bold", "axes.labelcolor": "#213b36", "axes.edgecolor": "#9dafa9",
                         "xtick.color": "#334941", "ytick.color": "#334941", "axes.titlepad": 10,
                         "axes.spines.top":False, "axes.spines.right":False, "svg.fonttype":"path",
                         "savefig.facecolor":"white", "axes.unicode_minus":False})


def save(fig, folder, name):
    for suffix in ("png", "svg"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)


def family(name):
    if name.startswith(("B0", "B1", "M2")):
        return "距离阈值与多数类对照"
    if "resnet" in name or "dino" in name:
        return "冻结视觉特征"
    return "传统特征与困难采样"


def label(name):
    return LABELS.get(name, name)


def seed_dir(root, candidate, seed):
    return root / candidate["directory"] / f"seed-{seed}"


def metrics_tables(root, cohort, tables):
    rows = []
    file_hashes = {p:file_sha(root / cohort["protocol"] / f"{p}.csv") for p in PHASES}
    if file_hashes != cohort["test_sha256"]:
        raise ValueError("Test manifests differ from the cohort lock")
    for name, candidate in cohort["candidates"].items():
        for seed in cohort["seeds"]:
            folder = seed_dir(root, candidate, seed)
            raw = json_at(folder / candidate["model"] / "val_metrics.json")
            v = raw["validation"]
            common = {"candidate":name, "model":candidate["model"], "seed":seed, "c":raw["c"],
                      "fit_select_seconds":raw["fit_select_seconds"], "model_bytes":raw["model_bytes"]}
            rows.append({**common, "split":"val", **v, "score_seconds":raw["val_score_seconds"]})
            for phase in PHASES:
                test = json_at(folder / phase / "metrics.json")
                if test["test_pairs_sha256"] != file_hashes[phase]:
                    raise ValueError("Test pair manifest hash mismatch")
                m = test["models"][candidate["model"]]
                if m["threshold"] != v["threshold"]:
                    raise ValueError("Test threshold differs from the validation lock")
                rows.append({**common, "split":phase, **m})
    raw_metrics = pd.DataFrame(rows)
    raw_metrics.to_csv(tables / "metrics_by_seed.csv", index=False)
    summary = raw_metrics.groupby(["split", "candidate"])[METRICS].agg(["mean","std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(tables / "metrics_summary.csv", index=False)
    costs = []
    for encoder in ("classic", "resnet50", "dinov2"):
        path = root / "artifacts/features" / f"{encoder}.json"
        item = json_at(path)
        n = item["images"] if encoder == "classic" else item["shape"][0]
        costs.append({"feature_family":encoder, "images":n, "seconds":item["seconds"],
                      "milliseconds_per_image":1000*item["seconds"]/n,
                      "device":item.get("device","cpu"), "jobs":item.get("jobs"),
                      "batch_size":item.get("batch_size"), "cache_sha256":item["cache_sha256"]})
    pd.DataFrame(costs).to_csv(tables/"feature_costs.csv",index=False)
    replacements = []
    for goal in (25,50):
        item = json_at(root/f"splits/hard_{goal}/provenance.json")
        for seed, details in item["seeds"].items():
            replacements.append({"target_percent":goal, "training_seed":seed,
                                 "target_replacements":details["target_slots"], "replaced":details["replacements"]})
    pd.DataFrame(replacements).to_csv(tables/"hard_replacements.csv",index=False)
    return raw_metrics, summary


def load_predictions(root, spec, seed, manifest):
    p = seed_dir(root, spec, seed) / "test_balanced" / (spec["model"] + "_predictions.parquet")
    df = pd.read_parquet(p).set_index("pair_id")
    if not df.index.is_unique or set(df.index) != set(manifest.index):
        raise ValueError(f"Incomplete predictions in {p}")
    df = df.loc[manifest.index]
    df["label"] = df.label.astype(int)
    if not df[["image_a","image_b","label"]].equals(manifest[["image_a","image_b","label"]]):
        raise ValueError(f"Prediction endpoints differ from the fixed manifest in {p}")
    return df


def roc_and_comparison(root, cohort, manifest, summary, figures, tables):
    seed = SEED_FOR_EXAMPLES
    groups = ["距离阈值与多数类对照", "传统特征与困难采样", "冻结视觉特征"]
    grouped = [[n for n in cohort["candidates"] if family(n) == group] for group in groups]
    fig, axes = plt.subplots(1,3, figsize=(14,5.7), layout="constrained")
    points = []
    for group, names, ax in zip(groups, grouped, axes):
        ax.plot([0,1],[0,1], linestyle=":", color="#cacfc9", linewidth=1)
        for j, n in enumerate(names):
            df = load_predictions(root, cohort["candidates"][n], seed, manifest)
            fpr, tpr, t = roc_curve(df.label, df.score)
            points.extend({"candidate":n, "seed":seed, "fpr":f, "tpr":r, "score_threshold":th} for f,r,th in zip(fpr,tpr,t))
            ax.plot(fpr,tpr,lw=1.6,color=COLORS[j%len(COLORS)], ls=("-" if j < 4 else "--"), label=label(n))
        ax.set(title=group, xlabel="假接受率 FAR", xlim=(0,1), ylim=(0,1.02), aspect="equal")
        ax.set_xticks([0,.25,.5,.75,1])
        ax.grid(alpha=.15)
        ax.legend(loc="upper left", bbox_to_anchor=(0,-.2), ncol=1, fontsize=8, frameon=False, borderaxespad=0)
    axes[0].set_ylabel("真接受率 TPR")
    fig.suptitle(f"同一批均衡测试对上的 ROC 曲线  ·  训练配对种子 {seed}", fontsize=14)
    save(fig, figures, "roc_balanced")
    pd.DataFrame(points).to_csv(tables/"roc_points_seed42.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.2, max(5.4,len(cohort["candidates"])*.38)), layout="constrained")
    block = summary.loc["test_balanced"].loc[list(cohort["candidates"])]
    ys=np.arange(len(block))
    for i,(metric,display,color) in enumerate([("balanced_accuracy","平衡准确率",COLORS[0]),("auc","ROC-AUC",COLORS[2])]):
        ax.errorbar(block[metric+"_mean"],ys+(.12 if i else -.12),
                    xerr=block[metric+"_std"],fmt="o" if i==0 else "s", markersize=5,color=color,
                    elinewidth=1.1,capsize=2,label=display)
    ax.set(yticks=ys, yticklabels=[label(n) for n in block.index], xlim=(.45,1.02),
           xlabel="跨训练配对种子的均值，横线为一个样本标准差", title="固定均衡测试对上的模块对照")
    ax.invert_yaxis()
    ax.axvline(.5, linestyle=":",color="#a7aba7")
    ax.grid(axis="x",alpha=.2)
    ax.legend(loc="lower right",frameon=False)
    save(fig, figures, "model_comparison")


def budget_curves(root, cohort, figures, tables):
    rows = []
    for count, rel in cohort["budget_dirs"].items():
        for seed in cohort["seeds"]:
            v = json_at(root / rel / f"seed-{seed}" / BUDGET_MODEL / "val_metrics.json")
            rows.append({"training_pairs":int(count), "seed":seed, "model":BUDGET_MODEL,
                         "fit_select_seconds":v["fit_select_seconds"], "model_bytes":v["model_bytes"],
                         **v["validation"]})
    df = pd.DataFrame(rows).sort_values(["training_pairs","seed"])
    df.to_csv(tables/"budget_by_seed.csv", index=False)
    mean = df.groupby("training_pairs").mean(numeric_only=True)
    sd = df.groupby("training_pairs").std(numeric_only=True)
    fig, axes = plt.subplots(1,2,figsize=(9,3.7),layout="constrained")
    for ax,key,title in [(axes[0],"auc","验证集表现"),(axes[0],"balanced_accuracy","验证集表现"),
                         (axes[1],"fit_select_seconds","拟合与验证选参耗时")]:
        lbl = {"auc":"ROC-AUC","balanced_accuracy":"平衡准确率","fit_select_seconds":"秒"}[key]
        color = COLORS[2] if key=="balanced_accuracy" else COLORS[0]
        ax.errorbar(mean.index, mean[key], yerr=sd[key], label=lbl, color=color, marker="o", capsize=3)
        ax.set(title=title, xlabel="训练图像对数", xticks=mean.index)
        ax.grid(axis="y",alpha=.18)
    axes[0].legend(frameon=False)
    axes[1].set_ylabel("秒")
    axes[1].set_ylim(bottom=0)
    save(fig,figures,"pair_budget")


def add_errors(rows, selection, info):
    pos = selection[selection.label == 1]
    neg = selection[selection.label == 0]
    rows.append({**info, "positive_pairs":len(pos), "negative_pairs":len(neg),
                 "positive_hits":int(pos.prediction.sum()), "false_rejects":int((pos.prediction == 0).sum()),
                 "false_accepts":int(neg.prediction.sum()), "recall":pos.prediction.mean(),
                 "frr":(pos.prediction == 0).mean(), "far":neg.prediction.mean()})


def cases_and_strata(root, cohort, manifest, figures, tables):
    images = pd.read_csv(root/cohort["protocol"]/"images.csv", dtype={"image_id":str}).set_index("image_id")
    writers = images.scribe_id
    quality = pd.read_csv(root/"reports/image_audit/image_quality.csv", dtype={"image_id":str}).set_index("image_id")
    white = quality.white_fraction
    lower, upper = white.loc[images.index[images.split=="train"]].quantile([.25,.75]).tolist()
    writer_rows, quality_rows = [], []
    classic_id = cohort["selected"]["classic"]
    classic = cohort["candidates"][classic_id]
    for route, name in cohort["selected"].items():
        if route not in {"classic","frozen"} or not name:
            continue
        spec = cohort["candidates"][name]
        for seed in cohort["seeds"]:
            preds = load_predictions(root, spec, seed, manifest)
            common = {"route":route,"candidate":name,"seed":seed}
            a, b = preds.image_a.map(writers), preds.image_b.map(writers)
            for w in sorted(writers.unique()):
                mask = (a == w)|(b == w)
                add_errors(writer_rows, preds[mask], {**common, "scribe_id":w, "test_images":int(
                    ((images.scribe_id==w) & (images.split=="test")).sum())})
            pair_white = np.maximum(preds.image_a.map(white), preds.image_b.map(white))
            if pair_white.isna().any():
                raise ValueError("Missing image quality measurements")
            tier = np.where(pair_white < lower, "low", np.where(pair_white < upper, "middle", "high"))
            for band in ("low","middle","high"):
                add_errors(quality_rows, preds[tier==band], {**common,"white_fraction_band":band,
                           "train_image_q25":lower,"train_image_q75":upper})
    writer_df = pd.DataFrame(writer_rows)
    writer_df.to_csv(tables/"per_scribe_by_seed.csv", index=False)
    writer_df.groupby(["route","candidate","seed"]).recall.mean().reset_index(name="macro_positive_recall").to_csv(
        tables/"macro_recall_by_seed.csv",index=False)
    quality_df = pd.DataFrame(quality_rows)
    quality_df.to_csv(tables/"white_fraction_by_seed.csv", index=False)
    classic_rows = writer_df[writer_df.route=="classic"]
    grouped = classic_rows.groupby("scribe_id")
    ordered = grouped.test_images.first().sort_values().index
    fig, axes = plt.subplots(1,2,figsize=(10,5.6),sharey=True,layout="constrained")
    ys = np.arange(len(ordered))
    ticks = [f"{WRITERS.get(w,w)}（{grouped.test_images.first()[w]} 图）" for w in ordered]
    for ax,key,title,color in [(axes[0],"recall","同书手对的召回率",COLORS[0]),
                               (axes[1],"far","涉及该书手的负对假接受率",COLORS[2])]:
        ax.barh(ys,grouped[key].mean()[ordered],xerr=grouped[key].std()[ordered],
                capsize=2, height=.6, color=color, alpha=.9)
        ax.set(title=title,yticks=ys,yticklabels=ticks,xlim=(0,1.03),xticks=[0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x",alpha=.14)
    fig.suptitle(f"逐书手表现  ·  {label(classic_id)}",fontsize=14)
    save(fig,figures,"per_scribe")
    fig, axes = plt.subplots(1,2,figsize=(9.2,3.6),layout="constrained")
    bands = ["low","middle","high"]
    for ax,key,title in zip(axes, ["frr","far"],["同书手假拒绝率 FRR","不同书手假接受率 FAR"]):
        for role,c in [("classic",COLORS[0]),("frozen",COLORS[2])]:
            block = quality_df[quality_df.route == role]
            if block.empty:
                continue
            gr = block.groupby("white_fraction_band")[key]
            ax.errorbar(range(3),gr.mean().reindex(bands),yerr=gr.std().reindex(bands),capsize=3,
                        color=c,marker="o",label={"classic":"传统模型","frozen":"含冻结特征模型"}[role])
        ax.set(title=title,xticks=range(3),xticklabels=["低","中","高"],ylim=(0,1),
               xlabel="一对图像中较高的纯白像素占比")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y",alpha=.15)
    axes[1].legend(frameon=False)
    save(fig, figures, "white_fraction_errors")
    seed = SEED_FOR_EXAMPLES
    df = load_predictions(root, classic, seed, manifest)
    threshold = json_at(seed_dir(root, classic,seed)/classic["model"]/"val_metrics.json")["validation"]["threshold"]
    other_id = cohort["selected"].get("frozen")
    if other_id:
        other_spec = cohort["candidates"][other_id]
        other = load_predictions(root, other_spec,seed,manifest)
        other_threshold = json_at(seed_dir(root,other_spec,seed)/other_spec["model"]/"val_metrics.json")["validation"]["threshold"]
    selected_cases = []
    fig, axes = plt.subplots(2,4, figsize=(10.6,5.5), layout="constrained")
    for pos,(actual,pred,title) in enumerate([(1,1,"同书手 · 正确接受"),(1,0,"同书手 · 错误拒绝"),
                                              (0,0,"不同书手 · 正确拒绝"),(0,1,"不同书手 · 错误接受")]):
        cell = df[(df.label==actual)&(df.prediction==pred)].copy()
        for ax in axes[:,pos]:
            ax.set_xticks([]); ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[0,pos].set_title(title, fontsize=11)
        if cell.empty:
            axes[0,pos].text(.5,.5,"本组无图像对",ha="center")
            continue
        median = cell.score.median()
        row = cell.assign(deviation=(cell.score-median).abs(), stable_id=cell.index).sort_values(
            ["deviation","stable_id"]).iloc[0]
        example = {"case":title, "pair_id":row.name, "seed":seed, "classic_candidate":classic_id,
                   "threshold":threshold,"class_score_median":median,
                   **row[["image_a","image_b","label","score","prediction"]].to_dict()}
        if other_id:
            example.update(other_candidate=other_id, other_score=other.loc[row.name,"score"],
                           other_threshold=other_threshold, other_prediction=other.loc[row.name,"prediction"])
        for ax,image_id in zip(axes[:,pos],[row.image_a,row.image_b]):
            record = images.loc[image_id]
            with Image.open(root/record.path) as im:
                ax.imshow(np.asarray(im.convert("L")),cmap="gray",vmin=0,vmax=255)
            ax.set_xlabel(WRITERS.get(record.scribe_id,record.scribe_id),fontsize=10)
        axes[1,pos].set_xlabel(f"{WRITERS.get(writers[row.image_b],writers[row.image_b])}\nSVM 分数 {row.score:+.3f}")
        selected_cases.append(example)
    fig.suptitle(f"固定均衡测试中的真实图像对  ·  {label(classic_id)}  ·  判同阈值 {threshold:+.3f}",fontsize=13)
    save(fig,figures,"prediction_examples")
    pd.DataFrame(selected_cases).to_csv(tables/"examples_seed42.csv",index=False)


def workflow(figures):
    fig, ax = plt.subplots(figsize=(11.3,4.3))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    def box(x,y,title,sub,color="#e5f0ec"):
        ax.text(x,y,f"{title}\n{sub}",ha="center",va="center",fontsize=10,linespacing=1.7,
                bbox=dict(boxstyle="round,pad=.65",facecolor=color,edgecolor="#9db6ac",linewidth=1.1))
    def arrow(x,y,u,v):
        ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="->",color="#46635b",lw=1.2))
    box(.09,.53,"两张单字图","各自提取特征")
    box(.32,.75,"路线 A · 传统特征","HOG、LBP、笔迹形态")
    box(.32,.30,"路线 B · 冻结特征","ResNet-50 或 DINOv2", "#e9eef6")
    box(.58,.54,"对称成对特征","差值绝对值、乘积与距离")
    box(.86,.54,"RBF-SVM","分数 ≥ 验证阈值则判同", "#f1eae1")
    arrow(.17,.57,.224,.72);arrow(.17,.48,.224,.34)
    arrow(.421,.74,.487,.59);arrow(.421,.31,.487,.48);arrow(.689,.54,.774,.54)
    ax.text(.70,.18,"传统路线另测 KISSME 距离；冻结特征可与传统特征拼接。",ha="center",fontsize=10,color="#405a51")
    ax.text(.50,.06,"先隔离历史测试图与近重复组，再在各集合内部配对。标准化、PCA 和度量参数仅从训练数据估计。",ha="center",fontsize=10)
    ax.set_title("从单字图像到同书手判断",fontsize=15)
    save(fig, figures, "workflow")


def captions(root, cohort, metrics):
    classic, frozen = (cohort["selected"][k] for k in ("classic", "frozen"))
    seed_list = "、".join(map(str, cohort["seeds"]))
    counts = metrics.groupby("split")[["n","positives","negatives"]].first()
    balanced, natural = (counts.loc[k] for k in PHASES)
    rows = [
        "# 图表与统计读法", "",
        f"历史目录恢复的图像按既定划分及近重复组隔离。验证集确定方法与每个模型的阈值。传统路线锁定为 **{label(classic)}**，含冻结视觉特征的路线锁定为 **{label(frozen)}**。[选择记录](../../results/cohort_lock.json)", "",
        "| 测试抽样 | 总对数 | 同书手对 | 不同书手对 |", "|---|---:|---:|---:|",
        f"| 控制书手组成并平衡正负对 | {balanced.n:,} | {balanced.positives:,} | {balanced.negatives:,} |",
        f"| 在现有测试图像中均匀抽取无序对 | {natural.n:,} | {natural.positives:,} | {natural.negatives:,} |", "",
        f"图中如有误差线，均表示三个训练配对种子（{seed_list}）的样本标准差。同一测试图可以参加多个配对，同一书手可出现于不止一对；这些误差线衡量训练配对波动，不能用作新篇目、新竹简或新书手上的置信区间。自然抽样结果同样依赖当前可恢复图像的类别比例。", "",
        "## 图注", "",
        "- **验证流程。** 两条路线都用对称特征对图像对评分。标准化、PCA、KISSME 和 SVM 只从训练样本拟合；选择 SVM 参数和判同阈值使用验证对。字符身份缺失，未进行监督内容投影。[PNG](workflow.png) · [SVG](workflow.svg)",
        "- **ROC 曲线。** 每个方法都在同一批均衡测试对上产生一组分数。图中固定展示种子 42；曲线各点所对应的阈值仅用于描述分数排序。表中的测试 ACC、FAR、FRR 使用各自验证阈值。[PNG](roc_balanced.png) · [SVG](roc_balanced.svg) · [坐标](../tables/roc_points_seed42.csv)",
        "- **模块对照。** 各行展示三个种子的平衡准确率和 AUC。困难采样百分比是预定替换目标，各类别配额与图像复用上限会限制替换数。指标聚合表同时收录自然抽样结果。[PNG](model_comparison.png) · [SVG](model_comparison.svg) · [逐模型逐种子指标](../tables/metrics_by_seed.csv) · [均值和标准差](../tables/metrics_summary.csv)",
        "- **训练对预算。** 对同一个传统特征 KISSME-SVM，在相同验证对上比较训练对数量。耗时含当次拟合和验证选参，排除特征提取。主实验串行比较多个分类器，共用相同特征族的训练降维器；各预算计时反映相应运行条件。[PNG](pair_budget.png) · [SVG](pair_budget.svg) · [逐种子记录](../tables/budget_by_seed.csv)",
        "- **各书手错误。** 左图的分母为该书手正对，右图的分母为任一端涉及该书手的负对。每个负对在两个书手各计一次。括号给出划入测试集的独立图像数。小类的误差可能由极少数笔迹样本主导。[PNG](per_scribe.png) · [SVG](per_scribe.svg) · [含 TP、FN、FP 和分母的表](../tables/per_scribe_by_seed.csv) · [各书手召回宏平均](../tables/macro_recall_by_seed.csv)",
        "- **图像留白分层。** 对每张图计算像素为纯白的比例，每对取两端的较大值，以训练图像占比的 25% 和 75% 分位点划分低、中、高。该指标反映裁切与墨迹覆盖，无法直接认定残损程度。仅作事后诊断。[PNG](white_fraction_errors.png) · [SVG](white_fraction_errors.svg) · [阈值、分母和错误率](../tables/white_fraction_by_seed.csv)",
        "- **真实成功与失败样例。** 固定种子 42，将传统模型的测试对按真值与预测分为四格，每格选分数最接近该格中位数的一对；并列时按 pair_id 排序。所示为原图、书手归属和 SVM 决策分数，分数越大越支持同书手。冻结路线对同一对的分数与判断保存在表中。[PNG](prediction_examples.png) · [SVG](prediction_examples.svg) · [样本对索引](../tables/examples_seed42.csv)",
        "",
    ]
    (root/"reports/figures/README.md").write_text("\n".join(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    args=parser.parse_args()
    root=args.root
    cohort = json_at(root/"results/cohort_lock.json")
    figures, tables = root/"reports/figures", root/"reports/tables"
    figures.mkdir(parents=True,exist_ok=True)
    tables.mkdir(parents=True,exist_ok=True)
    chinese_style()
    manifest = pd.read_csv(root/cohort["protocol"]/"test_balanced.csv",dtype={"pair_id":str,
                           "image_a":str,"image_b":str}).set_index("pair_id")
    metrics, summary = metrics_tables(root,cohort,tables)
    roc_and_comparison(root,cohort,manifest,summary,figures,tables)
    budget_curves(root,cohort,figures,tables)
    cases_and_strata(root,cohort,manifest,figures,tables)
    workflow(figures)
    captions(root,cohort,metrics)


if __name__=="__main__":
    main()
