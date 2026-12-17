# 弱标签重训与留组实验源码

[研究总览](../../reports/research_overview/README.md) · [下载清单与复算步骤](../../reports/research_overview/ARCHIVE.md) · [运行环境](requirements.txt)

先根据任务选择实验包。脚本沿用实验根目录的相对路径。只克隆仓库时没有大体积的训练数据、特征表和权重。各次实验的原始代码快照保留在对应压缩包中。

| 任务 | 入口 |
| --- | --- |
| 914、6,749、9,800 张字图的划分、拟合与交叉测试 | [实验说明](deliverables/README.md)、[划分](make_data.py)、[融合](fit_ours.py)、[Wang](wang/)、[MDR-Net](mdr/)、[复核](verify_package.py) |
| 15,000 张版的三轮候选组留出 | [原融合模型](legacy_holdout/)、[Wang 和 MDR-Net K=1](external_holdout/)、[共同测试题](panels/) |
| 图像干扰与归一化 | [七种图像输入](image_study/)、[特征归一化](norm_audit/) |
| 投影输入消融 | [部分中心化与融合](centering_study/)、[直接拼接与分块 L2](l2_ablation/) |
| 独立补充实验 | [岭回归输入处理](ridge_ablation/) |

文献挖掘 Agent 的[方法与运行命令](../../docs/scribe_evidence_agent.md)和[标注数据](../../data/scribe_evidence/)单独保存。旧版参考代码的恢复工具 [recover.py](legacy_holdout/reference/recover.py) 默认读取当前 Git 工作目录，也可通过 `--repo` 指定位置。
