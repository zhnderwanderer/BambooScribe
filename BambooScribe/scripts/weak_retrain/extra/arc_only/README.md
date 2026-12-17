# 单头余弦对照

`run.py` 依次调用 `bambooscribe.arc_head.train_head`，设置 CPU 3 线程。每档分别用训练清单中的 646、4,669、6,717 张字图训练。输入是发布包预计算的 9 组 384 维 DINOv2 向量。每个头训练 10 轮，训练种子直接取 42、123、2026。每个种子的两个头共享初始化和打乱顺序。

- `arcface_cosine` 使用角度间隔 0.25 弧度。
- `margin0_cosine` 将间隔调为 0，保持其他训练设置相同。
- 两种头都用 64 维归一化投影向量的原始余弦相似度打分，分数越高表示越可能归于同一组。验证阈值取本训练版本 1,200 个验证对上 Youden J 达到最大时的最高阈值。三套测试题共用这个阈值，每套 2,400 对。
- `summary.csv` 的 dataset 表示训练版本，panel 表示测试版本。跨训练集比较时应固定 panel。所有测试集按简与训练集隔离，篇目可重复，标签为候选书手分组。模型表现仅反映这些弱标签下的配对判别。
- 每个版本、模型、种子目录下的 `head.pt` 是权重，`lock.json` 记录验证阈值、类别和权重哈希。其余四份 CSV 是逐对分数，包含验证和三套测试。总计 18 份权重、18 份阈值和 72 份逐对分数。
- 在工程根目录执行 `python -B extra/arc_only/verify.py` 可从权重重新核对所有分数和阈值。`python -B extra/arc_only/run.py` 会重新训练并刷新本目录中的结果。运行依赖根目录中的 `datasets/`、`assets/bundle/features.npz`、`gpu4060/`、`bambooscribe/` 和同一 Python 环境。
