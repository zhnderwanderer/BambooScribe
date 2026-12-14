"""Replay locked decisions and compare a Siamese model with the selected traditional SVM on identical pairs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .cohort import LOCK, load
from .experiment import digest, read_table, write_json
from .model import measure

SIAMESE = Path("results/siamese")
OUT = Path("reports/siamese_comparison")
MODELS = ("svm", "siamese")
SEEDS = (42, 123, 2026)


def same_hash(path, expected):
    observed = digest(path)
    if observed != expected:
        raise ValueError(f"SHA256 differs from lock: {path}")
    return observed


def verified_predictions(path, pairs, threshold):
    frame = pd.read_parquet(path).set_index("pair_id")
    ids = pairs.pair_id
    if not frame.index.is_unique or set(frame.index) != set(ids):
        raise ValueError(f"Different pair IDs or multiplicity: {path}")
    frame = frame.loc[ids]
    for column in ("image_a", "image_b", "label"):
        if not np.array_equal(frame[column].astype(str), pairs[column].astype(str)):
            raise ValueError(f"{column} differs from fixed manifest: {path}")
    scores = frame.score.to_numpy(dtype=float)
    binary = frame.prediction.to_numpy()
    if not np.isfinite(scores).all() or not np.array_equal(scores >= threshold, binary):
        raise ValueError(f"Invalid scores or decisions that differ from frozen threshold: {path}")
    return scores, binary.astype(bool)


def locked_svm(cohort, seed, protocol):
    choice = cohort["selected"]["classic"]
    entry = cohort["candidates"][choice]
    model, run = entry["model"], Path(entry["directory"]) / f"seed-{seed}"
    lock_path = run / "locked_runs.json"
    same_hash(lock_path, cohort["fit_lock_sha256"][str(lock_path)])
    fit = load(lock_path)
    if fit["pair_seed"] != seed:
        raise ValueError("SVM fit seed mismatch")
    same_hash(protocol / f"train_{seed}.csv", fit["train_pairs_sha256"])
    same_hash(protocol / "val.csv", fit["val_pairs_sha256"])
    details = fit["models"][model]
    same_hash(run / model / "model.joblib", details["model_sha256"])
    test_ref = load(run / "test_balanced/metrics.json")
    same_hash(lock_path, test_ref["validation_lock_sha256"])
    same_hash(protocol / "test_balanced.csv", test_ref["test_pairs_sha256"])
    return {"name": choice, "threshold": details["validation"]["threshold"], "lock": lock_path,
            "validation": run / model / "val_predictions.parquet", "ref_val": details["validation"],
            "test": run / "test_balanced" / (model + "_predictions.parquet"), "ref_test": test_ref["models"][model]}


def check_metrics(measured, reference, description):
    for name in ("accuracy", "balanced_accuracy", "auc", "far", "frr"):
        if name in reference and not np.isclose(measured[name], reference[name], rtol=0, atol=1e-7):
            raise ValueError(f"{description}: {name} does not match the logged value")


def weighted_auc(y, order, group_starts, w):
    """Weighted Mann–Whitney statistic, assigning half credit to ties."""
    positive = np.add.reduceat((w * y)[order], group_starts)
    negative = np.add.reduceat((w * ~y)[order], group_starts)
    return np.dot(positive, np.cumsum(negative) - .5 * negative) / (positive.sum() * negative.sum())


def paired_bootstrap(images, pairs, outputs, draws=2000):
    test = images.loc[images.split.eq("test")].reset_index(drop=True)
    index = pd.Index(test.image_id)
    a, b = index.get_indexer(pairs.image_a), index.get_indexer(pairs.image_b)
    if min(a.min(), b.min()) < 0:
        raise ValueError("Pair outside final held-out images")
    groups = list(test.groupby("scribe_id",sort=True).indices.values())
    y = pairs.label.to_numpy(dtype=int).astype(bool)
    diff_hits = np.mean([(outputs["siamese",s][1] == y).astype(float) -
                         (outputs["svm",s][1] == y).astype(float) for s in SEEDS], axis=0)
    orderings = {}
    for key,(scores, _) in outputs.items():
        order = np.argsort(scores, kind="stable")
        starts = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
        orderings[key] = (order, starts)
    rng = np.random.default_rng(34501)
    estimates = []
    for n in range(draws + 1):
        counts = np.ones(len(index), dtype=int)
        if n:
            for group in groups:
                counts[group] = np.bincount(rng.integers(len(group), size=len(group)), minlength=len(group))
        weights = (counts[a] * counts[b]).astype(float)
        if not weights[y].sum() or not weights[~y].sum():
            continue
        ba = .5 * (np.average(diff_hits[y], weights=weights[y]) + np.average(diff_hits[~y], weights=weights[~y]))
        acc = np.average(diff_hits, weights=weights)
        auc = np.mean([weighted_auc(y,*orderings["siamese",s],weights) -
                       weighted_auc(y,*orderings["svm",s],weights) for s in SEEDS])
        estimates.append((acc, ba, auc))
    estimates = np.asarray(estimates)
    return pd.DataFrame({"metric":["accuracy","balanced_accuracy","auc"], "difference":estimates[0],
                         "lower":np.quantile(estimates[1:],.025,axis=0), "upper":np.quantile(estimates[1:],.975,axis=0),
                         "valid_bootstraps":len(estimates)-1})


def by_scribe(images, pairs, outputs):
    writers = images.set_index("image_id").scribe_id
    left = pairs.image_a.map(writers)
    right = pairs.image_b.map(writers)
    label = pairs.label.astype(int).to_numpy()
    rows = []
    for scribe in sorted(set(left) | set(right)):
        positive = (label == 1) & (left == scribe).to_numpy()
        negative = (label == 0) & ((left == scribe) | (right == scribe)).to_numpy()
        for seed in SEEDS:
            slot = dict(scribe=scribe,seed=seed,positive_pairs=int(positive.sum()),
                        negative_pairs_touching_scribe=int(negative.sum()))
            for name in MODELS:
                pred = outputs[name,seed][1]
                slot[name+"_positive_recall"] = float(pred[positive].mean()) if positive.any() else np.nan
                slot[name+"_far"] = float(pred[negative].mean()) if negative.any() else np.nan
            rows.append(slot)
    return pd.DataFrame(rows)


def plot_curves(y, outputs):
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(5.8,5), layout="constrained")
    grid = np.linspace(0,1,501)
    for model, name, color in [("svm","Traditional SVM","#155e75"),("siamese","Siamese","#a63d37")]:
        curves = []
        operating_points = []
        for seed in SEEDS:
            scores,pred = outputs[model,seed]
            fpr,tpr,_ = roc_curve(y,scores)
            interp = np.interp(grid, fpr, tpr)
            curves.append(interp)
            operating_points.append((pred[y==0].mean(),pred[y==1].mean()))
        ax.plot(grid,np.mean(curves,axis=0),label=name,color=color,lw=1.7)
        ax.fill_between(grid,np.min(curves,axis=0),np.max(curves,axis=0),color=color,alpha=.12)
        ax.scatter(*np.mean(operating_points,axis=0),s=22,color=color)
    ax.plot([0,1],[0,1],linestyle=":",color=".5",lw=.8)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="False acceptance rate",ylabel="True positive rate",aspect="equal")
    ax.legend(loc="lower right",frameon=False)
    for ext in ("png","svg"):
        fig.savefig(OUT / f"roc.{ext}",dpi=300)
    plt.close(fig)


def summarize(scores, disagreements, intervals, pairs, epochs, scribes):
    table = scores.loc[scores.part.eq("test")]
    gap = intervals.set_index("metric")
    lines = ["# 同一批清华简单字对上的书手验证", "",
        f"监督 SVM 与孪生网络分别在同一批 {len(pairs):,} 个测试对上作答。同书手和异书手分别为 "
        f"{(pairs.label.astype(int)==1).sum():,} 对和 {(pairs.label.astype(int)==0).sum():,} 对。"
        "每次比较固定成对清单和训练配对种子，按各自验证集选定的阈值判定。", "",
        "| 模型 | ACC | Balanced accuracy | ROC-AUC | FAR | FRR |", "|---|---:|---:|---:|---:|---:|"]
    for model,name in [("svm","传统 SVM"),("siamese","孪生网络")]:
        part = table.loc[table.model.eq(model)]
        columns = []
        for m in ("accuracy","balanced_accuracy","auc","far","frr"):
            mean,sd = part[m].mean(),part[m].std()
            columns.append(f"{mean:.4f} ± {sd:.4f}" if m=="auc" else f"{mean*100:.2f}% ± {sd*100:.2f}")
        lines.append("| "+name+" | "+" | ".join(columns)+" |")
    lines += ["", "两个模型逐种子使用同一份训练清单（每种子 3,000 对）、同一批单字像素和同一份验证清单，"
              "本次训练均未另外添加增强。传统模型采用监督学习的 KISSME 距离及 RBF-SVM。"
              "孪生网络按 Wang 等论文图表重建，包含由公开资料补足的结构及训练设置。这里的差值衡量两套已训练实现，"
              "论文作者的原始权重及其在这些配对上的表现仍未知。[结构与训练设置依据](../siamese_architecture.md)",
              "", "表中为种子 42、123、2026 的均值 ± 样本标准差，百分比指标的标准差单位为百分点。"
              "均衡测试正负各半，因此 ACC 与 balanced accuracy 的点估计相同。[逐种子验证与测试指标](metrics.csv)", "",
              "## 验证集选择", "",
              "| 训练配对种子 | 孪生网络最佳轮次 / 实际轮次 | 孪生网络验证 BA | 孪生网络验证 AUC | 传统 SVM 验证 BA | 传统 SVM 验证 AUC |",
              "|---:|---:|---:|---:|---:|---:|"]
    valid = scores.loc[scores.part.eq("validation")].set_index(["seed","model"])
    for seed in SEEDS:
        siam = valid.loc[(seed,"siamese")]
        svm = valid.loc[(seed,"svm")]
        best,actual = epochs[seed]
        lines.append(f"| {seed} | {best} / {actual} | {100*siam.balanced_accuracy:.2f}% | {siam.auc:.4f} | "
                     f"{100*svm.balanced_accuracy:.2f}% | {svm.auc:.4f} |")
    lines += ["", "## 逐对差值与不确定性", "",
              "| 孪生网络减传统 SVM | 平均差 | 图像端点 bootstrap 95% 区间 |",
              "|---|---:|---:|"]
    for metric,label in [("accuracy","ACC（百分点）"),("balanced_accuracy","Balanced accuracy（百分点）"),("auc","ROC-AUC")]:
        r=gap.loc[metric]
        mult=1 if metric=="auc" else 100
        lines.append(f"| {label} | {r.difference*mult:+.4f} | [{r.lower*mult:+.4f}, {r.upper*mult:+.4f}] |")
    lines += ["", "先保留每个固定种子上两模型的配对，再在每个书手类别内对测试图像有放回重抽。"
              "同一张图在所有配对、模型和种子中共享抽样次数，每对权重为两端次数的乘积。"
              "每轮重算差值并取三种子均值，用 2,000 次重抽的 2.5%、97.5% 分位数形成区间。"
              "真实篇目、简号和增强血缘未知，该区间只反映已观察书手与图像端点的变动。"
              "[配对区间](paired_bootstrap.csv)", "", "## 哪些判断发生了变化", "",
              "| 训练配对种子 | 两者都对 | 仅传统 SVM 对 | 仅孪生网络对 | 两者都错 | 净多判对（孪生网络） |",
              "|---:|---:|---:|---:|---:|---:|"]
    for seed,group in disagreements.groupby("seed"):
        total = group.sum(numeric_only=True)
        lines.append(f"| {seed} | {total.both_correct:,} | {total.svm_only_correct:,} | {total.siamese_only_correct:,} | "
                     f"{total.both_wrong:,} | {total.siamese_only_correct-total.svm_only_correct:+,} |")
    group = scribes.groupby("scribe").mean(numeric_only=True)
    gap = group.siamese_positive_recall - group.svm_positive_recall
    name = gap.abs().idxmax()
    change = float(gap.loc[name])
    count = int(group.loc[name,"positive_pairs"])
    lines += ["", f"按书手统计，正对召回率绝对差最大的是 {name}（{count} 个同书手对，三种子平均差 "
              f"{100*change:+.2f} 个百分点，孪生网络减传统 SVM）。各书手正对数量差异大，此描述未作多重比较校正。"
              "负对错误率按涉及该书手的负对计算，一对在两端书手各计一次。[逐书手召回率与 FAR](by_scribe.csv)",
              "", "同书手和异书手的分歧数可分别查看。多种子结果共用测试对，三次判定不能按三倍的独立样本量解释。"
              "[按真实类别拆分的分歧数](disagreements.csv) · [逐对决策](paired_predictions.parquet)", "",
              "![相同测试对上的 ROC 曲线](roc.png)", "",
              "图　曲线为三种子 ROC 的逐点均值，阴影为三次运行的范围。圆点为按各自验证阈值得到的三个测试工作点均值。"
              "[矢量图](roc.svg)", "",
              "此比较使用后续历史子集中能够恢复和隔离的测试图。用于归属的类别、成对分布与准备流程均随实验固定，"
              "结果不能直接外推至王等发布的完整图像集或独立篇目。[数据审计](../data_audit.md) · [复核记录](verification.json)", ""]
    (OUT / "report.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cohort = load(LOCK)
    protocol = Path(cohort["protocol"])
    if tuple(cohort["seeds"]) != SEEDS:
        raise ValueError("Different training seeds in original cohort")
    same_hash(protocol/"protocol.json", cohort["protocol_sha256"])
    # Verify existence and correctness of all fit locks before opening any new test predictions.
    siamese_cohort = load(SIAMESE / "cohort_lock.json")
    same_hash(LOCK,siamese_cohort["svm_cohort_sha256"])
    same_hash(protocol/"protocol.json",siamese_cohort["protocol_sha256"])
    same_hash(protocol/"test_balanced.csv",siamese_cohort["test_sha256"])
    same_hash(Path("configs/siamese.json"),siamese_cohort["config_sha256"])
    networks, epochs = {}, {}
    for seed in SEEDS:
        lock_path = SIAMESE / f"seed-{seed}/locked_run.json"
        same_hash(lock_path,siamese_cohort["locks"][str(seed)])
        entry = load(lock_path)
        for file,hash_field in [(protocol/f"train_{seed}.csv","train_sha256"),(protocol/"val.csv","val_sha256"),
                                (protocol/"images.csv","images_sha256"),(lock_path.parent/"best.pt","checkpoint_sha256"),
                                (lock_path.parent/"val_predictions.parquet","val_predictions_sha256"),
                                (lock_path.parent/"history.json","history_sha256"),(LOCK,"svm_cohort_sha256")]:
            same_hash(file,entry[hash_field])
        for file in ("siamese.py", "siamese_model.py"):
            same_hash(Path(__file__).with_name(file),entry["code_sha256"][file])
        epochs[seed] = (entry["epoch"], entry["epochs_trained"])
        if entry["seed"] != seed or not np.isfinite(entry["threshold"]):
            raise ValueError(f"Invalid Siamese lock for seed {seed}")
        networks[seed] = {"threshold":entry["threshold"],"lock":lock_path,
                          "validation":lock_path.parent/"val_predictions.parquet", "ref_val":entry["val_metrics"],
                          "test":lock_path.parent/"test_predictions.parquet"}
    for seed,network in networks.items():
        test_status = load(network["lock"].parent / "test_metrics.json")
        same_hash(network["lock"], test_status["fit_lock_sha256"])
        same_hash(protocol / "test_balanced.csv", test_status["test_sha256"])
        same_hash(network["test"], test_status["predictions_sha256"])
        network["ref_test"] = test_status
    splits = {part:read_table(protocol / name) for part,name in [("validation","val.csv"), ("test","test_balanced.csv")]}
    same_hash(protocol/"test_balanced.csv",cohort["test_sha256"]["test_balanced"])
    y = splits["test"].label.to_numpy(dtype=int)
    if (len(y), y.sum()) != (2400,1200):
        raise ValueError("Expected exactly 1,200 positive and 1,200 negative test pairs")
    images = read_table(protocol/"images.csv")
    outputs, provenance, metrics, decisions = {}, {}, [], []
    aligned = splits["test"].copy()
    for seed in SEEDS:
        models = {"svm":locked_svm(cohort,seed,protocol), "siamese":networks[seed]}
        for model,item in models.items():
            provenance[f"{model}/{seed}"] = {tag:digest(item[tag]) for tag in ("lock","validation","test")}
            for part,pairs in splits.items():
                labels = pairs.label.to_numpy(dtype=int)
                scores, pred = verified_predictions(item[part],pairs,item["threshold"])
                values = measure(labels,scores,item["threshold"])
                check_metrics(values,item.get("ref_val" if part=="validation" else "ref_test",{}),f"{seed} {model} {part}")
                metrics.append({"model":model, "seed":seed, "part":part, **values})
                if part == "test":
                    outputs[model,seed] = scores,pred
                    aligned[f"{model}_score_{seed}"] = scores
                    aligned[f"{model}_decision_{seed}"] = pred
        svm_hit = outputs["svm",seed][1] == y
        siamese_hit = outputs["siamese",seed][1] == y
        for label in (0,1):
            active = y==label
            decisions.append(dict(seed=seed,label=label,both_correct=int((svm_hit & siamese_hit & active).sum()),
                                  svm_only_correct=int((svm_hit & ~siamese_hit & active).sum()),
                                  siamese_only_correct=int((~svm_hit & siamese_hit & active).sum()),
                                  both_wrong=int((~svm_hit & ~siamese_hit & active).sum())))
    measures, disagreements = pd.DataFrame(metrics), pd.DataFrame(decisions)
    intervals = paired_bootstrap(images,splits["test"],outputs)
    mean = measures.query("part=='test'").groupby("model").mean(numeric_only=True)
    for row in intervals.itertuples(index=False):
        if not np.isclose(row.difference, mean.at["siamese",row.metric] - mean.at["svm",row.metric],atol=1e-12):
            raise ValueError(f"Paired bootstrap point estimate differs from direct mean {row.metric}")
    OUT.mkdir(parents=True,exist_ok=True)
    measures.to_csv(OUT/"metrics.csv",index=False)
    disagreements.to_csv(OUT/"disagreements.csv",index=False)
    intervals.to_csv(OUT/"paired_bootstrap.csv",index=False)
    aligned.to_parquet(OUT/"paired_predictions.parquet",index=False)
    scribes = by_scribe(images,splits["test"],outputs)
    scribes.to_csv(OUT/"by_scribe.csv",index=False)
    plot_curves(y,outputs)
    write_json(OUT/"verification.json",{"svm":cohort["selected"]["classic"],"cohort_lock_sha256":digest(LOCK),
               "siamese_cohort_lock_sha256":digest(SIAMESE/"cohort_lock.json"),
               "test_pairs_sha256":digest(protocol/"test_balanced.csv"),"val_pairs_sha256":digest(protocol/"val.csv"),
               "bootstrap_seed":34501,"bootstrap_replicates":2000,"fit_and_prediction_sha256":provenance})
    summarize(measures,disagreements,intervals,splits["test"],epochs,scribes)
    print(intervals.to_string(index=False))


if __name__=="__main__":
    main()
