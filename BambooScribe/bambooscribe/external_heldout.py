"""Apply frozen verification models to the recoverable rows of Liakopoulos et al.'s pair list."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .experiment import DEFAULT_CACHE, FeatureCache, digest, read_table, write_json
from .model import measure
from .split import pairs_frame

BASE = Path("external_protocol")
SPLIT = Path("splits/archive_pilot/images.csv")
SOURCE = BASE / "test_pairs.csv"
MAPPING = BASE / "historical_path_matches.csv"
UNIQUE = BASE / "final_coverage_unique.csv"
ROWS = BASE / "final_coverage_rows.csv"
COVERAGE = BASE / "final_coverage.json"
COHORT = Path("results/cohort_lock.json")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare():
    pairs = read_table(SOURCE)
    if digest(SOURCE) != load(BASE / "summary.json")["sha256"]:
        raise ValueError("Third-party pair manifest has changed")
    matches = read_table(MAPPING)
    images = read_table(SPLIT)
    # Join through the exact Git tree path already audited for each local image.
    test = images.loc[images.split.eq("test")].copy()
    test["historical_path"] = test.label_source.str.split(":", n=1).str[1]
    matched = matches.merge(test[["historical_path", "image_id", "scribe_id"]], how="left",
                            on="historical_path", validate="many_to_one")
    matched.loc[matched.pixel_status.ne("decoded"), "image_id"] = pd.NA
    checked = matched.dropna(subset=["image_id"])
    if checked.image_id.duplicated().any() or not checked.scribe.eq(checked.scribe_id).all():
        raise ValueError("Ambiguous third-party path match or conflicting writer label")
    path_ids = checked.set_index("manifest_path").image_id
    pairs["source_row"] = np.arange(1, len(pairs) + 1)
    pairs["source_image_1"] = pairs.path1.map(path_ids)
    pairs["source_image_2"] = pairs.path2.map(path_ids)
    pairs["heldout_endpoints"] = pairs[["source_image_1", "source_image_2"]].notna().sum(axis=1)
    kept = pairs.loc[pairs.heldout_endpoints.eq(2)].copy()
    kept["image_a"] = kept[["source_image_1", "source_image_2"]].min(axis=1)
    kept["image_b"] = kept[["source_image_1", "source_image_2"]].max(axis=1)
    writers = test.set_index("image_id").scribe_id
    expected = kept.image_a.map(writers).eq(kept.image_b.map(writers)).astype(int)
    if not kept.label.astype(int).eq(expected).all() or kept.image_a.eq(kept.image_b).any():
        raise ValueError("Invalid pair target or repeated endpoints")
    unique = kept[["image_a", "image_b", "label"]].drop_duplicates()
    unique = pairs_frame(unique.itertuples(index=False, name=None))
    unique.to_csv(UNIQUE, index=False)
    kept = kept.merge(unique, how="left", on=["image_a", "image_b", "label"], sort=False, validate="many_to_one")
    kept[["source_row", "path1", "path2", "source_image_1", "source_image_2", "pair_id", "label"]].to_csv(ROWS, index=False)
    statuses = pairs.groupby(["label", "heldout_endpoints"]).size()
    full_unordered = pairs[["path1", "path2"]].apply(np.sort, axis=1, result_type="expand").drop_duplicates()
    ready = {"source_sha256": digest(SOURCE), "mapped_paths_sha256": digest(MAPPING), "image_split_sha256": digest(SPLIT),
             "source_rows": len(pairs), "source_unique_pairs": len(full_unordered),
             "source_unique_images": len(matches), "source_images_in_final_holdout": len(checked),
             "images_in_eligible_pairs": len(set(unique.image_a) | set(unique.image_b)),
             "eligible_rows": len(kept), "eligible_unique_pairs": len(unique),
             "eligible_rows_by_label": kept.label.value_counts().to_dict(),
             "eligible_unique_by_label": unique.label.value_counts().to_dict(),
             "source_rows_by_heldout_endpoints": {str(label):{str(i):int(statuses.get((label,i),0)) for i in (0,1,2)}
                                                 for label in ("0","1")},
             "original_row_order": "1-based data row, header omitted, same file order and multiplicity",
             "unique_unordered_rule": "first occurrence of sorted final image IDs",
             "hashes": {ROWS.name:digest(ROWS), UNIQUE.name:digest(UNIQUE)}}
    write_json(COVERAGE, ready)
    return ready


def score():
    lock, coverage = load(COHORT), load(COVERAGE)
    if digest(SPLIT) != coverage["image_split_sha256"] or any(digest(BASE/k) != v for k,v in coverage["hashes"].items()):
        raise ValueError("External eligibility inputs have changed since preparation")
    if digest(Path(lock["protocol"]) / "protocol.json") != lock["protocol_sha256"]:
        raise ValueError("Cohort protocol differs from lock")
    source_rows = pd.read_csv(ROWS, dtype={"pair_id": str})
    all_results = []
    for route, choice in lock["selected"].items():
        candidate = lock["candidates"][choice]
        directory, model_name = Path(candidate["directory"]), candidate["model"]
        features = ["resnet50", "dinov2"] if route == "frozen" else []
        cache = FeatureCache(SimpleNamespace(cache=DEFAULT_CACHE,
                             embedding=[f"{f}=artifacts/features/{f}.npz" for f in features]))
        images, a, b, yu, unique = cache.batch("test", UNIQUE)
        positions = pd.Index(unique.pair_id).get_indexer(source_rows.pair_id)
        if (positions < 0).any() or not np.array_equal(source_rows.label.to_numpy(), yu[positions]):
            raise ValueError("Original-row labels disagree with unique-pair manifest")
        for seed in lock["seeds"]:
            run = directory / f"seed-{seed}"
            fit_lock = run / "locked_runs.json"
            if digest(fit_lock) != lock["fit_lock_sha256"][str(fit_lock)]:
                raise ValueError("Training lock was modified")
            fitted = load(fit_lock)
            if cache.files != fitted["cache_sha256"]:
                raise ValueError("Features differ from selection lock")
            spec = fitted["models"][model_name]
            model_path = run / model_name / "model.joblib"
            if digest(model_path) != spec["model_sha256"]:
                raise ValueError("Model payload differs from selection lock")
            model = joblib.load(model_path)
            threshold = spec["validation"]["threshold"]
            if threshold != model.threshold:
                raise ValueError("Model threshold differs from validation lock")
            scores = model.score(images, a, b)
            scored = unique.copy()
            scored["score"] = scores
            scored["prediction"] = (scores >= threshold).astype(int)
            target = BASE / "heldout_predictions" / f"{route}_{seed}.parquet"
            target.parent.mkdir(exist_ok=True)
            scored.to_parquet(target, index=False)
            for unit, idx in [("published_rows", positions), ("unique_unordered", np.arange(len(unique)))]:
                metrics = measure(yu[idx], scores[idx], threshold)
                all_results.append({"route":route, "choice":choice, "model":model_name, "seed":seed,
                                    "evaluation_unit":unit, **metrics})
    pd.DataFrame(all_results).to_csv(BASE / "heldout_metrics.csv", index=False)
    write_json(BASE / "heldout_scoring.json", {"cohort_lock_sha256":digest(COHORT),
               "coverage_sha256":digest(COVERAGE), "metrics_sha256":digest(BASE / "heldout_metrics.csv"),
               "source_rows":str(ROWS), "unique_pairs":str(UNIQUE),
               "predictions_sha256":{p.name:digest(p) for p in sorted((BASE / "heldout_predictions").glob("*.parquet"))}})
    write_report(pd.DataFrame(all_results), lock, coverage)
    print(pd.DataFrame(all_results).groupby(["route","evaluation_unit"])[["auc","balanced_accuracy","accuracy"]].mean())


def write_report(results, lock, coverage):
    route_names = {"classic":"传统特征", "frozen":"冻结特征路线"}
    unit_names = {"published_rows":"保留原始行频数", "unique_unordered":"唯一无序对"}
    lines = ["# 后续研究配对表中可恢复的测试子集", "",
             f"Liakopoulos 等发布了 {coverage['source_rows']:,} 行测试配对。本次只保留两个端点都位于课设最终测试集的行，"
             f"共 {coverage['eligible_rows']:,} 行（{coverage['eligible_rows']/coverage['source_rows']:.2%}），涉及 "
             f"{coverage['images_in_eligible_pairs']:,} 张图。每行保留原始顺序与重复次数。"
             f"按无序图像对去重后留有 {coverage['eligible_unique_pairs']:,} 对，占原表全部 "
             f"{coverage['source_unique_pairs']:,} 个唯一对的 {coverage['eligible_unique_pairs']/coverage['source_unique_pairs']:.2%}。"
             " [后续研究](https://arxiv.org/abs/2603.13877) · [按路径与最终图像 ID 核对的行表](final_coverage_rows.csv)",
             "", "| 统计口径 | 同书手对 | 不同书手对 | 总数 |", "|---|---:|---:|---:|"]
    for key, kind in [("eligible_rows_by_label","published_rows"),("eligible_unique_by_label","unique_unordered")]:
        counts = coverage[key]
        lines.append(f"| {unit_names[kind]} | {counts['1']:,} | {counts['0']:,} | {counts['1']+counts['0']:,} |")
    lines += ["", "## 冻结模型结果", "",
              f"使用全项目验证集已选定的传统模型 `{lock['selected']['classic']}` 与冻结特征模型 "
              f"`{lock['selected']['frozen']}`，沿用对应种子的验证阈值。下表为训练配对种子 42、123、2026 的均值 ± 样本标准差。"
              "多行指向同一对时复用同一次预测。[选型与阈值记录](../results/cohort_lock.json) · [各次运行的全部指标](heldout_metrics.csv)",
              "", "| 路线 | 统计口径 | ACC | Balanced accuracy | ROC-AUC | FAR | FRR |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for (route, unit), block in results.groupby(["route","evaluation_unit"], sort=False):
        values = []
        for metric in ["accuracy","balanced_accuracy","auc","far","frr"]:
            mean, sd = block[metric].mean(), block[metric].std()
            values.append(f"{mean:.4f} ± {sd:.4f}" if metric == "auc" else f"{100*mean:.2f}% ± {100*sd:.2f}")
        lines.append(f"| {route_names[route]} | {unit_names[unit]} | " + " | ".join(values) + " |")
    lines += ["","百分比指标的标准差单位为百分点。两种口径间的变化来自重复对的权重。"
              "文件可恢复性和最终测试图筛选也会改变书手构成。重复使用同一张图使样本对之间相关。"
              "这项补充评估使用第三方已发表配对表的可恢复部分，完整第三方实验与 Wang 等主论文仍各有独立的训练和评测条件。",
              "", "逐个唯一对的分数和预测保存于 [预测目录](heldout_predictions/)，可依据原始行表中的 `pair_id` "
              "恢复每行结果。全套原始图像、匹配清单与锁定模型就位后，在项目根目录执行复算命令。",
              "", "```bash", "python -m bambooscribe.external_heldout prepare",
              "python -m bambooscribe.external_heldout score", "```", ""]
    (BASE / "heldout_subset.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "score"])
    args = cli.parse_args()
    with threadpool_limits(limits=2):
        if args.action == "prepare":
            print(json.dumps(prepare(), ensure_ascii=False))
        else:
            score()
