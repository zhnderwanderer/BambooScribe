"""Compare the validation-selected classifiers on the same 2,400 balanced test pairs."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from . import efe_report as report
from .efe_design import ROUTES, SEEDS, read
from .experiment import read_table
from .siamese_compare import paired_bootstrap, same_hash
from .visualize import chinese_style, plt, save

PHASE = "test_balanced"
CLASSIC = ("classic", "previous")
NETWORK = ("shared", "siamese")
METRICS = {"balanced_accuracy": "BA", "auc": "AUC"}


def verified_inputs():
    lock, old = read(report.LOCK), read(report.OLD_LOCK)
    protocol = Path(old["protocol"])
    same_hash(protocol / "protocol.json", old["protocol_sha256"])
    manifests = {phase: read_table(protocol / f"{phase}.csv") for phase in report.PHASES}
    for phase in report.PHASES[1:]:
        same_hash(protocol / f"{phase}.csv", lock["test_manifests"][phase])
        same_hash(protocol / f"{phase}.csv", old["test_sha256"][phase])
    pairs = manifests[PHASE]
    if not pairs.pair_id.is_unique or pairs.label.value_counts().to_dict() != {"0": 1200, "1": 1200}:
        raise ValueError("Expected the locked 2,400 unique balanced test pairs")
    rows, predictions = [], {}
    report.read_efe(rows, predictions, manifests, lock)
    report.read_previous(rows, predictions, manifests, old, protocol)
    report.read_siamese(rows, predictions, manifests, protocol)
    raw = pd.DataFrame(rows).loc[lambda x: x.phase.eq(PHASE)].set_index(["route", "arm", "seed"])
    return lock, old, pairs, read_table(protocol / "images.csv"), predictions, raw


def display_roster(lock, old):
    winners = [(route, lock["selected"][route]["arm"]) for route in ROUTES]
    names = {}
    for route, arm in winners:
        if arm == "previous":
            method = "此前经典 SVM" if route == "classic" else "此前冻结特征 SVM"
        else:
            method = report.ARM_NAME[arm]
        names[route, arm] = f"{report.ROUTE_NAME[route]}冠军（{method}）"
    names.setdefault(CLASSIC, "此前经典 SVM")
    names[NETWORK] = "重训孪生网络"
    identifiers = {}
    for route, arm in names:
        if arm == "previous":
            identifiers[route, arm] = old["selected"]["classic" if route == "classic" else "frozen"]
        elif arm == "siamese":
            identifiers[route, arm] = "siamese"
        else:
            identifiers[route, arm] = lock["routes"][route][arm][str(SEEDS[0])]["program_id"]
    return winners, names, identifiers


def absolute_table(raw, names, identifiers):
    rows = []
    for model, name in names.items():
        for metric in METRICS:
            scores = [float(raw.loc[(*model, seed), metric]) for seed in SEEDS]
            rows.append(dict(route=model[0], arm=model[1], model_id=identifiers[model], label=name, metric=metric,
                             **{f"seed_{s}": v for s, v in zip(SEEDS, scores)}, mean=np.mean(scores)))
    return pd.DataFrame(rows)


def paired_table(winners, raw, predictions, images, pairs):
    rows = []
    for target in winners:
        for reference in (NETWORK, CLASSIC):
            if target == reference:
                continue
            outputs = {}
            for seed in SEEDS:
                # The shared helper subtracts the SVM slot from the Siamese slot.
                outputs["siamese", seed] = predictions[*target, seed, PHASE]
                outputs["svm", seed] = predictions[*reference, seed, PHASE]
            intervals = paired_bootstrap(images, pairs, outputs, draws=2000)
            for ci in intervals.loc[intervals.metric.isin(METRICS)].itertuples(index=False):
                diffs = [raw.loc[(*target, seed), ci.metric] - raw.loc[(*reference, seed), ci.metric]
                         for seed in SEEDS]
                np.testing.assert_allclose(np.mean(diffs), ci.difference, atol=1e-10, rtol=0)
                rows.append(dict(route=target[0], arm=target[1], reference_route=reference[0],
                                 reference_arm=reference[1], metric=ci.metric,
                                 **{f"seed_{s}": d for s, d in zip(SEEDS, diffs)}, difference=ci.difference,
                                 lower=ci.lower, upper=ci.upper, valid_bootstraps=ci.valid_bootstraps,
                                 requested_bootstraps=2000, bootstrap_seed=34501))
    return pd.DataFrame(rows)


def mean_roc(y, scores):
    """Average the three piecewise-linear empirical ROCs, retaining vertical jumps."""
    curves = [roc_curve(y, score, drop_intermediate=False)[:2] for score in scores]
    grid = np.unique(np.concatenate([fpr for fpr, _ in curves]))
    interpolated = []
    for fpr, tpr in curves:
        knots, starts, counts = np.unique(fpr, return_index=True, return_counts=True)
        first, last = tpr[starts], tpr[starts + counts - 1]
        idx = np.searchsorted(knots, grid)
        left, right = first[idx].copy(), last[idx].copy()
        between = knots[idx] != grid
        hi = idx[between]
        alpha = (grid[between] - knots[hi-1]) / (knots[hi] - knots[hi-1])
        left[between] = right[between] = last[hi-1] + alpha * (first[hi] - last[hi-1])
        interpolated.append(np.column_stack([left, right]).ravel())
    return grid.repeat(2), np.mean(interpolated, axis=0)


def plot(pairs, predictions, raw, names):
    chinese_style()
    y = pairs.label.to_numpy(dtype=int)
    fig, (main, detail) = plt.subplots(1, 2, figsize=(8.8, 5.15), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.085, right=.975, bottom=.27, top=.85, wspace=.28)
    fig.suptitle("同一批字图对上的书手判别", x=.085, ha="left", weight="bold", fontsize=15)
    palette = ["#0b6259", "#b14a28", "#3d5995", "#795587"]
    styles = ["-", "--", "-.", ":"]
    for (model, name), color, style in zip(names.items(), palette, styles):
        runs = [predictions[*model, seed, PHASE] for seed in SEEDS]
        x, z = mean_roc(y, [scores for scores, _ in runs])
        mean_auc = np.mean([raw.loc[(*model, seed), "auc"] for seed in SEEDS])
        np.testing.assert_allclose(auc(x, z), mean_auc, atol=1e-10, rtol=0)
        op = np.mean([(binary[y == 0].mean(), binary[y == 1].mean()) for _, binary in runs], axis=0)
        for ax in (main, detail):
            ax.plot(x, z, color=color, ls=style, lw=1.65, label=f"{name}   {mean_auc:.4f}")
            ax.plot(*op, marker="o", markersize=4.9, markeredgecolor="white", markeredgewidth=.5, color=color)
    for ax, xmax, title in [(main, 1., "完整 ROC"), (detail, .20, "误报率 0–20% 区间")]:
        ax.plot([0, xmax], [0, xmax], color="#9da9a6", lw=.8, ls=(0, (2, 4)), zorder=0)
        ax.set(xlim=(0, xmax), ylim=(0, 1.01), title=title, xlabel="误报率（不同书手判为同一书手）")
        ax.grid(axis="both", alpha=.19, lw=.6)
    main.set_ylabel("真正率（同一书手召回率）")
    fig.legend(*main.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.08, .02),
               ncol=2, frameon=False, fontsize=9, title="曲线及平均 AUC  ·  圆点为验证阈值对应的平均工作点",
               alignment="left", handlelength=3)
    save(fig, report.OUT, "selected_roc")


def write_notes(values, intervals, names):
    lines = ["# 验证冠军与重训孪生网络", "",
             "均衡测试集含 1,200 个同书手对和 1,200 个异书手对。曲线是三条逐种子 ROC 在相同误报率处的算术平均。"
             "图例给出三个 AUC 的平均，圆点给出三个验证阈值在测试集上的平均误报率和平均真正率。",
             "", "![验证冠军与对照的 ROC](selected_roc.png)", "",
             "[矢量图](selected_roc.svg) · [模型与候选编号](selected_by_seed.csv) · [配对区间数据](selected_paired.csv)", "",
             "| 模型 | 指标 | 种子 42 | 种子 123 | 种子 2026 | 平均 |", "|---|---|---:|---:|---:|---:|"]
    for row in values.itertuples(index=False):
        lines.append(f"| {row.label} | {METRICS[row.metric]} | {row.seed_42:.4f} | {row.seed_123:.4f} | "
                     f"{row.seed_2026:.4f} | {row.mean:.4f} |")
    lines.extend(["", "每次 bootstrap 在测试集内按书手分层，有放回抽取字图。图像对的权重取两端字图抽取次数的乘积。"
                  "同一组权重用于两模型和三个种子，先算各种子的差值再平均。95% 区间取 2,000 次重复的分位数，"
                  "描述这组书手内的图像抽样波动。BA 与 AUC 差值均以 0–1 的原量纲表示。",
                  "", "| 验证冠军 | 减去的对照 | 指标 | 平均差值 | 配对 95% 区间 |", "|---|---|---|---:|---:|"])
    for row in intervals.itertuples(index=False):
        lines.append(f"| {names[row.route,row.arm]} | {names[row.reference_route,row.reference_arm]} | "
                     f"{METRICS[row.metric]} | {row.difference:+.4f} | [{row.lower:+.4f}, {row.upper:+.4f}] |")
    (report.OUT / "selected_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    lock, old, pairs, images, predictions, raw = verified_inputs()
    winners, names, identifiers = display_roster(lock, old)
    values = absolute_table(raw, names, identifiers)
    intervals = paired_table(winners, raw, predictions, images, pairs)
    plot(pairs, predictions, raw, names)
    values.to_csv(report.OUT / "selected_by_seed.csv", index=False)
    intervals.to_csv(report.OUT / "selected_paired.csv", index=False)
    write_notes(values, intervals, names)


if __name__ == "__main__":
    main()
