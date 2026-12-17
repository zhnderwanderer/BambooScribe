# BambooScribe 三套弱标签重训

打开 `deliverables/index.html` 即可离线阅读结果。切换测试题时，同一表内每行都使用完全相同的 2,400 个字对，选择“各自测试”时除外。建议先看文献例字题，再看合并题。比较训练数据时固定题目，比较四个模型时统一用随机种子 42。

## 数据依据

| 训练版本 | 图数 | 训练 / 验证 / 测试图 | 简数 | 候选组数 | 训练可见组 |
|---|---:|---:|---:|---:|---:|
| mined 文献例字 | 914 | 646 / 125 / 143 | 250 | 4 | 4 |
| propagated 文献同简扩展 | 6,749 | 4,669 / 974 / 1,106 | 250 | 4 | 4 |
| merged 文献加历史图 | 9,800 | 6,717 / 1,452 / 1,631 | 410 | 13 | 12 |

- 数据源为 [BambooScribe 的固定版本](https://github.com/zhnderwanderer/BambooScribe/tree/85ec07059a6953d50489d561a9f388fc26faa26b/BambooScribe)和 [CHUBS-15k 发布包](https://github.com/zhnderwanderer/BambooScribe/releases/tag/chubs15k-v1)。`assets/NOTICE.txt`、`assets/LICENSE-CHUBS.txt` 记录来源和许可。本地训练使用仓库的重建实现。三套标签均属研究用候选归属，不能直接当作书手真值。
- `inputs/round2.csv` 中的文献例字通过释字或图形自动定位，保留来源、页码、定位办法、争议和待复核状态。`inputs/same_slip.csv` 在一简一人的假设下扩展。`inputs/slip_merge.csv` 再结合历史书手图匹配。三者均按图号去重。原图库的组别没有直接用作 15,000 张图的训练答案。
- 历史匹配沿用仓库提供的检索分数，要求双向、分数至少 0.95、领先至少 0.10。同一简至少两种不同的字支持同一历史归属且没有冲突才整简传播。仅用 15k 内的匹配与文献合并，覆盖 9,625 张。加上库外同简证据支撑的 124 张池内字图，再保留双字种条件未满足、但自身有历史匹配的 51 张，得到 9,800 张。比 6,749 张多 3,051 张，其中 536 张自身有匹配，2,515 张由简内推断。排除疑似补写的 07D-72-21。单字种即整简传播的 11,118 张宽松版未纳入训练。
- 肖芸晓 A 与赖怡璇尹至组在篇、简归属上高度重叠，暂合并为 Yin Zhi。史桢英 A、B 分列为 Shi A 和 Shi B，历史组 Huang Men 另列。李氏良臣组归入 Liang Chen。合并版中《别卦》只有一张测试图。可从 `make_data.py` 查到全部映射，从各版 `counts.csv` 核对类别计数。
- 跨版本保持同一支简的原划分。训练按每个种子 15,000 对、验证 1,200 对、测试 2,400 对生成，正负各半，使用仓库按组和组间组合分摊的配对方案。训练对只供成对模型和响应特征使用。ArcFace 投影和 MDR-Net 的监督对象是训练分区的单张图。测试题实际使用的图数少于或等于测试分区图数，详见 `pairs.csv`。

## 模型与选择

| 模型 | 重新拟合的部分 | 选择原则 |
|---|---|---|
| Wang 孪生网络 | 共享图像编码器及对比损失，32 对一批，最多 12 轮 | 验证集平衡准确率，平局取较高 AUC，按仓库规则早停 |
| MDR-Net K=1 | 网络及分类头，每轮遍历训练图一次，训练 100 轮 | 验证集选轮次，报告余弦相似度，另保存后验分数 |
| ArcFace 融合 | 64 维投影、类别中心、响应模型、特征搜索、标准化和逻辑回归 | 投影固定 10 轮，边际 0.25。在训练折上从 1,953 项选 16 项 |
| EFE 特征 SVM | 传统和冻结图像特征的成对比较、响应模型、特征搜索、标准化和 RBF 核 SVM | 在训练折上从 1,647 项选 16 项 |

1. 对 9,800 张不重复图像统一重算 HOG、LBP、形态、背景与 1,120 维轮廓转角。三个训练版本按图号取子集。仅冻结的 DINOv2-small 图像向量取自校验通过的发布包。没有重新训练 DINOv2 主干。
2. 按训练简分五折。每个训练字对生成监督特征时，排除两端所在折。验证和测试用仅在训练分区拟合的变换。两种方案各保留两个预定项，新增 14 项按三个训练种子的平均增益减去四分之一个样本标准差进行逐步选择。融合方案里 mix_cos 表示同组后验内积，mix_overlap 表示归一化投影的余弦相似度经线性缩放到 0 至 1。
3. 两种自研方案各跑 42、123、2026 三个种子，共用本版本选出的特征。报告样本标准差。Wang 跑了 42 和 123，MDR-Net 只跑种子 42。各方法横向比较统一用 42，另报 Wang 两次训练和自研方法三次训练。所有方法用验证集最大化 Youden J，平局取更高阈值。跨版本测试保持原训练版的阈值。
4. 首轮曾使用仓库的轮廓缓存。本机从相同原图复算时出现差异，故全套重新训练，以本机重算轮廓的结果为主。差异数据见 ink_checks.json 和 contour_comparison.csv。首轮输出单独留存。18 个分类器从归档特征表复算的 108,000 条分数与原记录完全一致。独立从投影权重重建特征时，文献版验证集有两条分数恰好等于旧阈值的记录因浮点尾差改变判定。重新按原规则计算验证阈值后均恢复一致。两套测试的预测没有变化。

## 限制和敏感性

原划分和仓库的历史实验有关。当前验证衡量候选书手归属的一致性，不能单凭准确率推断真实书手数量。文献例字题只覆盖尹至、史 A、史 B，史 A 与史 B 的直接比较占 400 个负对。排除这些题后类别不均衡，宜比较 BA 和 AUC。old_grouping 仅将当前测试题中史 A、史 B、Huang Men 之间的负对作为同组重算，未重训网络。

篇号只作为审计字段。用训练图的篇号查候选组，把未见篇号各自视为一组，三个版本的测试题都能判对 100%。图像中可能存在篇别、纸背纹理或采集特征等线索。仅背景对照基于去掉墨迹邻域后计算的 28 维直方图，以两端的绝对差和均值训练 ExtraTrees。把样本限定为跨篇对也无法彻底排除篇别影响。若后续目标是验证真实书手，优先补同篇异手、跨篇同手的独立专家标注。

## 文件索引

| 文件 | 用法 |
|---|---|
| comparison.csv | 中文表，3 个训练版本 × 3 套题 × 4 种方法，种子 42 |
| scores.csv、cross_scores.csv、averages.csv | 各自测试和共享测试、完整交叉测试、跨种子汇总 |
| pairs.csv、splits.csv、features.csv、feature_overlap.csv | 测试对组成、数据划分、16 项特征及各版本共有项 |
| sensitivity.csv、cross_checks.csv、group_scores.csv | 争议处理、跨篇和异简等子集、文献例字题按组分解 |
| paired_deltas.csv、slip_influence.csv | 训练版本间成对差及每次移除一支简后的 BA 差。未将重复字对当成独立样本估算置信区间 |
| arc_replay.csv、ink_checks.json、background.csv | 预测回放、轮廓重算核验、背景对照 |
| parallel.csv、wang_seeds.csv | 并行训练的四种对照，以及王氏网络第二种子验证结果 |
| *_pairs.csv.gz、../panels/ | 可逐对核查的分数、预测和对应字图。压缩表可用 pandas.read_csv 直接读取 |

## 复现

使用 Windows、Python 3.13.7、CUDA 12.8 版 PyTorch 2.9.1、RTX 5060 Laptop 8 GB。精确包版本在根目录 requirements.txt。建议从压缩包解到独立短路径。以解压根目录为当前目录，使用独立虚拟环境，执行以下命令。

```powershell
python -m pip install -r requirements.txt
python -B verify_package.py
python -B verify_arc.py
python -B evaluate_all.py --tables-only
python -B extra_report.py
```

以上是完整版的校验和重新出表流程，直接使用归档权重和预测。重做 GPU 交叉推理可再执行 `python -B evaluate_all.py`。原训练和正式复验使用 CUDA，CPU 与其他浮点内核可能给出略有差异的分数。仅加载自己信任的模型文件。

从头重训时使用一个新的空实验目录，从完整版复制根目录的 Python 脚本、requirements.txt，以及 assets、inputs、bambooscribe、gpu4060、extra 中的脚本与说明和下列两个训练子目录中的代码。Wang 只复制 wang 下的两个 Python 文件。MDR 复制 mdr 根下的训练与回放脚本、mdr/mdr4060 与 mdr/bambooscribe。不要复制已有的 models、runs、outputs、panels 或数字种子目录，已有的训练结果会触发跳过或恢复。可以直接运行完整版中的 `python -B prepare_fresh.py 新目录` 完成该复制。进入新目录执行以下命令。

```powershell
python -B make_data.py
python -B fit_ours.py
python -B background_control.py
python -B gpu_queue.py
python -B evaluate_all.py
```

补充实验在主实验完成后执行下列命令。单头余弦的两个间隔共用训练顺序，分类器对照复用本轮新训练折的 16 项特征。Wang 的种子 123 首轮结束后从检查点恢复，随后采用主存缓存、按批传入显卡，训练仍为每批 32 对，验证和测试每批 64 张。三套输入均经逐位核对。重训可直接用同一缓存方案。

```powershell
python -B extra/arc_only/run.py
python -B extra/arc_only/verify.py
python -B extra/fusion_svm/fit.py
python -B extra/fusion_svm/score.py
python -B extra/wang123/launch_host.py mined
python -B extra/wang123/launch_host.py propagated
python -B extra/wang123/launch_host.py merged
python -B extra/wang123/check.py
python -B extra_report.py
```

若需单独还原输入，从 [BambooID-4060.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/chubs15k-v1/BambooID-4060.zip) 取 bundle 放入 assets，保持其中 8 个文件的原始字节。训练使用新的 datasets 清单。原始发布包的组别和配对表不参与新任务的监督。
