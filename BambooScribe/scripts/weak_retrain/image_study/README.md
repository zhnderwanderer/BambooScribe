# 旧版 CHUBS-15k 图像预处理对照

[实验结论与汇总指标](../../../reports/weak_retrain/image_study/README.md)

本轮只改变图像输入。统一执行灰度等比补边、大津法二值分支、冻结 DINOv2-small、传统特征、ArcFace 投影与融合验证器。用 11 个候选组的三轮整组留出评估旧版 2,400 个测试字对。各组标签表示研究假设，训练和测试简互斥。没有改动 914、6,749、9,800 张版的任何重训结果。

## 文件与用途

- `BambooScribe-15k-preprocess.zip` 可单独解压复算。包含报告、逐对预测、各轮分组及训练清单、所选特征、分类器、投影权重、验证和测试字对的 111 列特征。为减小体积，训练特征表和像素缓存留在本地实验目录。复算无须这两类缓存。
- `BambooScribe-15k-inputs.zip` 可单独解压到空目录重新训练。包含同一批原图、参考特征、锁定清单及本次脚本。只把 `legacy_holdout/classic.npz` 和 `prep/hinge.npz` 用作原图分支一致性检查。新训练只读本次重算出的图像特征。DINOv2 权重通过指定版本及 SHA-256 取回，未打包。
- `BambooScribe-15k-views.zip` 提供六套原尺寸 PNG、对应标识、原图到处理图的尺寸记录和分割质检。每个版本的 15,000 张 PNG 位于 `image_study/views/<版本>.zip`。字图按标识对应，六套并非 90,000 个独立样本。
- 仓库中的脚本位于 `scripts/weak_retrain/image_study`。以下命令在相应压缩包解压后的根目录运行，根目录应有 `image_study`、`assets`、`legacy_holdout`、`gpu4060` 和 `bambooscribe`。三种压缩包用途不同，分开解压可以避免混淆原结果和重训结果。

## 复算已有模型与分数

原环境为 Windows、Python 3.13.7。先激活对应 Python 环境。复算阶段使用 CPU。请只加载来源可信的 joblib 权重。

```powershell
python -m pip install -r requirements.txt
python -B image_study/evaluate.py --require-all --replay
python -B image_study/breakdown.py
python -B image_study/report.py
```

`results/replay.csv` 复核 108 个分类器各自的验证和测试分数。它从保存的 111 列字对特征开始重算，同时核对权重和文件摘要。这一步不重复图像编码或拟合投影。按随机种子和留出轮分别用验证集选择阈值，不用测试集定阈值。

## 从原图重训

在训练输入包的空白实验副本中运行。编码使用 CUDA，原机为 RTX 5060 Laptop。预留约 15 GB 工作空间。第一条 Python 单行命令创建工作目录并校验或下载固定的 DINOv2-small。无网络时可预先将匹配权重放到 `prep/dinov2-small`。预览脚本依赖 Windows 微软雅黑字体，可以跳过。

```powershell
python -m pip install -r image_study/requirements-image.txt
python -B -c "from pathlib import Path; from bambooscribe.frozen import checkpoints; Path('image_study/features').mkdir(exist_ok=True); checkpoints('dinov2',Path('prep'))"
python -B image_study/render_views.py --workers 5
python -B image_study/classic_views.py --workers 6
python -B image_study/encode.py --batch 96 --views A F B C D E
python -B image_study/qc.py
python -B image_study/preview.py
python -B image_study/batch_fit.py
python -B image_study/breakdown.py
python -B image_study/report.py
```

重新训练时 `batch_fit.py` 按 A、F、B、C、D、E 运行，每个版本内并行执行三轮留组，结束后自动执行完整复算。中断后可以用同一命令恢复已锁定阶段。若本地库版本或硬件不同，浮点计算可能略有差异。独立复训的结果请按新模型重新解读。

## 结果怎么读

- `locked` 在每轮沿用原图的 16 项表达式，所有模型参数仍重新训练。`search` 用每轮三个训练种子联合选择表达式。两个版本共享同一组新提取的底层特征。
- 每轮训练 3 个随机种子，分别为 42、123、2026。对每个字对先在符合组别条件的轮次中平均判定，再在字对和种子上等权平均。AUC 始终先按轮次和种子算，不能跨模型拼接原始分数。
- `summary.csv` 的 `all` 分别给出两端组已见和至少一端组未见的同一批 2,400 对。`both_possible` 保留 1,527 对，其中 327 对为负对，应看 BA。正对代表候选同组，负对代表候选异组。
- `diagnostics.csv` 提供同简、同篇异简、跨篇及限定四组的比较。`contributions.csv` 将准确率变化拆成五类互斥字对，最后一列相加即总变化。`cross_groups.csv` 保留 314 个跨篇正对涉及的四个候选组明细。
- `slip_summary.csv` 和 `group_deletion.csv` 每次删去与指定简或组相关的全部测试对，衡量变化幅度，不重新训练。样本会重复使用，删除范围不能作为置信区间。
- `qc/fields.csv` 给出掩膜质检字段。背景校正、插值和重新阈值化都会影响前景，掩膜差异不能代替人工笔画标注。

## 来源

原图来自 CHUBS，旧版实验清单来自 BambooScribe 的 CHUBS-15k 发布版。随包保留 `assets/NOTICE.txt` 和 `assets/LICENSE-CHUBS.txt`。A 保留 PNG 内容，B 至 F 为本次生成的灰度图变体，具体步骤见 `render_views.py`。CHUBS 原作者没有确认这些候选书手标签。

## 补充对照 G

原定六版中，硬阈值可能改变笔画边界。检查部分主实验结果后，增加一个探索性对照 G，把暗像素及周围 1.5 个原图像素的灰度保持不变，1.5 至 5 像素间平滑过渡到 85% 灰底和 15% 原图。不改变原图尺寸，不做墨色归一化。G 也保留更多近邻纹理，所以与 B 的差不能直接当作真实笔锋的贡献。三版对照位于训练输入包的 image_study/soft/examples.html。

复算包中 G 的 18 个额外分类器按下列命令单独复核。`soft/results` 同时含 A 和 G 便于配对对照，A 直接复用主实验，合并计数时只增加 G 的 64,800 条分数。

```powershell
python -B image_study/soft_edges.py evaluate
python -B image_study/soft_compare.py metrics
python -B image_study/report.py
```

从头训练时，在原定六版重训完成后执行以下命令。G 的 15,000 张 PNG 会写到 `image_study/views/G.zip`。单独下载的原定六版字图包不包含 G。

```powershell
python -B image_study/soft_edges.py
python -B image_study/soft_compare.py
python -B image_study/soft_compare.py metrics
python -B image_study/report.py
```

## 跨篇排序诊断

两组实验都完成后运行 `python -B image_study/cross_auc.py`，再运行 `python -B image_study/report.py`。程序只读取测试分数与分组，不调整阈值。每个模型分别在至少一端未见的字对上计算三种 AUC，依次覆盖全部字对、仅跨篇字对和限定四个候选组的跨篇字对。三轮、三个种子的 AUC 等权平均，见 `results/cross_auc_mean.csv`。AUC 用于评价正负对排序，不能直接换算为固定阈值下的跨篇召回率。



脚本与实验包中的源码一致。运行时按上面的包目录执行，所需文件的 SHA-256 见 [训练输入清单](inputs.json)。
