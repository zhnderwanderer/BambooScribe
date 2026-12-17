# 清华简书手验证研究归档

[研究总览](README.md) · [全部附件](https://github.com/zhnderwanderer/BambooScribe/releases/tag/research-20261217) · [逐文件清单](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/archive-files.csv) · [SHA-256 校验值](SHA256SUMS.txt)

本次归档包括 26 个 ZIP，共 7,851,751,602 字节，约 7.31 GiB。阶段性的独立发布包有部分重叠。GitHub 的源码下载包不含这些附件。

- **看答辩**　[正式版 PPTX](../基于度量学习的清华简书手鉴别_答辩.pptx)、[讲人话版 PPTX](../基于度量学习的清华简书手鉴别_答辩_讲人话版.pptx)、[讲稿](story/defense.md)、[构建脚本](../../scripts/defense/README.md)和[字例核查](story/case.csv)均可从仓库单独获取。
- **读实验**　见[文献标注](../../docs/scribe_evidence_agent.md)、[三套弱标签重训](../weak_retrain/README.md)、[图像预处理](../weak_retrain/image_study/README.md)及[同题对比](comparison_seed42.csv)。离线浏览三套重训结果只需下载 `results`。
- **复核指标**　下文提供从逐对预测复算的命令。复核定稿的未见组结果无需下载七套图像特征。
- **重新训练**　先读[脚本索引](../../scripts/weak_retrain/README.md)和[三套重训说明](../../scripts/weak_retrain/deliverables/README.md)。早期 15,000 张版的[构建记录](../../gpu4060/BUILD.md)、[ArcFace 及背景消融](../arc15k/README.md)、[MDR-Net K=1](../mdr_k1/README.md)保留在原位置。

## 三套弱标签重训及工作记录

| 文件 | MiB | 内容 |
| --- | ---: | --- |
| [BambooScribe-results.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-results.zip) | 26.56 | 三套弱标签的离线报告、划分、指标及预测。解压后打开 `deliverables/index.html`。 |
| [BambooScribe-retrain.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-retrain.zip) | 821.57 | 三套弱标签的重训工程、图像、特征、模型权重、验证和测试预测。内含上一行的结果。 |
| [BambooScribe-research-records.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-research-records.zip) | 0.73 | 文献定位和对齐的中间数据、整理脚本、训练日志和早期运行记录。 |
| [BambooScribe-archive-reference.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-archive-reference.zip) | 136.69 | 早期训练输出，供版本核查。定稿重训结果见 `retrain`。 |

## 文献和逐简标签的四个版本

各包保留当期代码、表格和方法说明，建议分别解压。图数表示覆盖量，各阶段有重叠。图像可从上面的重训包或下方的 `15k-inputs` 取得。

| 文件 | MiB | 内容 |
| --- | ---: | --- |
| [BambooScribe-agent-pilot.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-agent-pilot.zip) | 0.46 | 首轮文献试采，50 条候选判断、450 张定位字图。 |
| [BambooScribe-agent-expanded.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-agent-expanded.zip) | 0.88 | 第二轮扩采，914 张可逐字定位的例字，附来源和定位依据。 |
| [BambooScribe-same-slip.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-same-slip.zip) | 3.55 | 在一简一人的假设下按简传播，覆盖 6,749 张。 |
| [BambooScribe-9800.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-9800.zip) | 3.90 | 合并文献、同简扩展和历史图匹配，覆盖 9,800 张。 |

## 15,000 张版的泛化实验

原来的按简测试中，所有测试组都在训练中出现过。留组实验固定 2,400 对测试题，轮流将候选书手组排除在训练和验证之外。定稿模型在至少一端所属组未见时的三种子平均准确率为 77.08%。与外部模型比较时只取三方均跑完的种子 42，定稿模型为 76.90%。MDR-Net K=1 的种子 123 只有两轮，未用于三轮比较。

| 文件 | MiB | 内容 |
| --- | ---: | --- |
| [BambooScribe-15k-inputs.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-15k-inputs.zip) | 319.16 | CHUBS 重建集、单字裁图、单图特征、字位清单、测试对和留组配置。 |
| [BambooScribe-15k-holdout.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-15k-holdout.zip) | 13.65 | 原融合模型的三轮留组划分、权重、逐对预测和统计。 |
| [BambooScribe-15k-normalization.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-15k-normalization.zip) | 143.41 | 特征归一化对照、训练和评测字对特征表、留组中间结果。 |
| [BambooScribe-generalization.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-generalization.zip) | 108.08 | 部分中心化、双分支融合、投影输入消融。含投影和分类器、逐对分数及复核脚本。 |
| [BambooScribe-external-holdout.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-external-holdout.zip) | 513.70 | Wang 孪生网络及 MDR-Net K=1 的本地复建、权重与留组成绩。 |
| [BambooScribe-15k-preprocess.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-15k-preprocess.zip) | 257.50 | 七种预处理的实现、字位映射、模型、验证和测试特征、结果与图例。 |
| [BambooScribe-15k-views.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-15k-views.zip) | 496.79 | 早期 A 至 F 六种图像的集合及预览，未收录后续的 G。 |

### 从逐对预测复核结果

下载 `15k-preprocess`、`15k-holdout`、`15k-normalization` 和 `generalization` 四个包，保留完整文件名，放到同一空目录。在该目录执行下面的命令。脚本使用 Python 标准库，根据字对、分组和逐对预测重新计算指标，无需 GPU。

```sh
python -m zipfile -e BambooScribe-15k-preprocess.zip .
python -m zipfile -e BambooScribe-15k-holdout.zip .
python -m zipfile -e BambooScribe-15k-normalization.zip .
python -m zipfile -e BambooScribe-generalization.zip .
python -B centering_study/verify.py
python -B l2_ablation/verify.py
```

脚本会在各自的文件夹内重新生成 `verify.csv`，可与[部分中心化复核表](centering/verify.csv)和[投影输入复核表](l2_ablation/verify.csv)对照。重新计算指标与重新训练模型是两个步骤。测试集已用于多轮方案比较，仍需要独立材料进行最终盲测。

## 图像预处理的七套训练特征

[图像消融](../weak_retrain/image_study/README.md)中的 A 至 G 分别对应下表。每个包都含相应图像、合并后的单图特征和九份训练字对特征。验证与测试特征随 `15k-preprocess` 提供。这里 A 至 G 表示图像处理方法，与留组轮次的字母无关。

| 文件 | MiB | 内容 |
| --- | ---: | --- |
| [BambooScribe-view-A.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-view-A.zip) | 389.08 | 原图。 |
| [BambooScribe-view-B.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-view-B.zip) | 397.30 | 统一背景。 |
| [BambooScribe-view-C.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-view-C.zip) | 470.77 | 局部光照校正。 |
| [BambooScribe-view-D.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-view-D.zip) | 468.09 | 墨迹居中。 |
| [BambooScribe-view-E.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-view-E.zip) | 469.18 | 墨色标准化。 |
| [BambooScribe-view-F.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-view-F.zip) | 397.39 | 光照校正、统一背景与居中。 |
| [BambooScribe-view-G.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-view-G.zip) | 450.65 | 保留笔画边缘，减弱远处背景。 |

## 补充实验

[岭回归输入消融](ridge_ablation/README.md)单独保存，未计入答辩主结论。需要复算表格时，在前述四个包的目录中解压 `ridge-replay`，运行 `python -B ridge_ablation/verify.py` 即可。下表中的分轮权重供模型回放。

| 文件 | MiB | 内容 |
| --- | ---: | --- |
| [BambooScribe-ridge-replay.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-ridge-replay.zip) | 217.75 | 岭回归输入消融的脚本、分类器、预测表、回放与复核结果。 |
| [BambooScribe-ridge-weights-A.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-ridge-weights-A.zip) | 323.71 | 留组轮次 A 的九份岭回归权重。 |
| [BambooScribe-ridge-weights-B.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-ridge-weights-B.zip) | 394.84 | 留组轮次 B 的九份岭回归权重。 |
| [BambooScribe-ridge-weights-C.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/BambooScribe-ridge-weights-C.zip) | 662.64 | 留组轮次 C 的九份岭回归权重。 |

## 完整性与材料来源

[下载 SHA256SUMS.txt](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/SHA256SUMS.txt)。若下载了全部压缩包及 [archive-files.csv](https://github.com/zhnderwanderer/BambooScribe/releases/download/research-20261217/archive-files.csv)，可在文件所在目录运行 `sha256sum -c SHA256SUMS.txt`。Windows 可用 `Get-FileHash -Algorithm SHA256 -LiteralPath .\BambooScribe-results.zip` 核对单个文件。清单按每个包内的相对路径、解压字节数和 CRC32 列出成员。

字图来自 [CHUBS](https://github.com/thunlp/Chujian)，见[原始版本与改动记录](../../scripts/weak_retrain/assets/NOTICE.txt)及 [Apache-2.0 许可](../../scripts/weak_retrain/assets/LICENSE-CHUBS.txt)。组别是本项目依据文献、简号及图像匹配整理的候选归属。项目保留证据出处及定位记录，第三方论文全文、独立图版原件、通用预训练模型缓存、软件环境、临时下载分片和中途恢复训练用的重复断点未打包。
