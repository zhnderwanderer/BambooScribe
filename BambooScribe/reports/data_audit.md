# 清华简书手鉴别数据审计

2026 年 12 月 8 日，在后续研究的历史版本中找到 **3,379 张可解码单字图、11 个书手类别**。这些图足以开展按图像与近重复组隔离的探索性验证。王海洋等发表的完整数据为 15,745 张，本次无法从原作者所列网盘取得该版本，也没有独立核验其按篇目隔离的划分。课设的分数适用于恢复出的历史子集。[原论文](https://doi.org/10.1038/s40494-026-02416-8) · [历史图像目录](https://github.com/dimiliakop/ScribeVerification/tree/8bfcc7a9f35b9bfc537a5c0041637e1578db2670/data/BambooSlipsDataset)

## 获取与出处

| 来源 | 实际核查 | 证据 |
|---|---|---|
| 原论文 Data availability 所指的 GitHub | 固定版本 `19ec700915f538b40a9c5b303407345107d4da85` 的树仅含 README 和 LICENSE。六次提交均无图像。发布页无 Release。 | [固定版本](https://github.com/LMJ557557/Dataset-of-Tsinghua-Bamboo-Slip-Scribe-Verification-Using-Siamese-Networks/tree/19ec700915f538b40a9c5b303407345107d4da85) |
| 两个 Google Drive 文件 | 两个匿名文件页均返回 HTTP 401，下载最终到达 Google 登录页。已连接账户的元数据接口对两个 ID 均返回 404，无法判断文件是否已删除或仅限指定账户。 | [匿名探测记录与上游文档 SHA256](source_status.json) |
| 百度网盘现行链接与上一版本链接 | 两个提取码均能通过请求校验，两份文件目录均返回 `errno=-21` 及“该分享已被取消”。 | [匿名探测记录](source_status.json) |
| Liakopoulos 等后续研究的 Git 记录 | 提交 `8bfcc7a9f35b9bfc537a5c0041637e1578db2670` 下的竹简目录存有实图。逐文件读取 PNG、验证结构并加载像素。下一次变更移除了该目录。 | [公开历史](https://github.com/dimiliakop/ScribeVerification/commits/main/data/BambooSlipsDataset) · [逐文件 SHA256、字节数、校验结果](historical_inventory.csv) |

原仓库许可证为 Mingjun Li 于 2025 年发布的 MIT，措辞针对软件及随附文档。本次核查未找到能明确覆盖后续仓库历史图像及其底本的独立再分发许可。原始文件保存在本机只读目录。如对外分发图像或包含图像的拼图，须先核实权利范围。[原仓库许可证](https://github.com/LMJ557557/Dataset-of-Tsinghua-Bamboo-Slip-Scribe-Verification-Using-Siamese-Networks/blob/19ec700915f538b40a9c5b303407345107d4da85/LICENSE)

## 文件数与类别覆盖

| 单字图数量 | 训练侧 | 保留侧 | 合计 |
|---|---:|---:|---:|
| 原作者发表数量 | 12,595 | 3,150 | 15,745 |
| 后续历史树中的文件条目 | 1,890 | 1,586 | 3,476 |
| 其中零字节文件 | 51 | 46 | 97 |
| 通过像素解码的图像 | **1,839** | **1,540** | **3,379** |

恢复数约为论文总数的 21.46%。各类别覆盖程度不同，最大类别 Huang Men 仅恢复 636/5,353，最小类别 Bie Gua 恢复 14/40。其中 Bie Gua 的历史训练目录仅有六张可用图，逐类估计尤其不稳定。后续作者另发的固定配对表涉及 3,140 个测试路径，其中 1,539 个能在本次恢复文件中匹配到像素。图像数和样本对数须分别解读。[分书手数量](image_audit/available_by_scribe.csv) · [后续配对清单的像素覆盖](../external_protocol/historical_coverage.json)

![按原作者书手类别列出的发布数量与本次解码数量](image_audit/available_by_scribe.png)

图 1　浅色条为原作者发表数量，深色条为本次成功解码数量。右端文字给出“已解码 / 已发表”。[矢量图](image_audit/available_by_scribe.svg)

## 逐图信息和标签边界

| 字段 | 依据与解释 |
|---|---|
| `image_id`、`path` | 以原始目录内完整相对路径的 SHA256 前 24 个十六进制字符作项目 ID，逐图验证唯一。训练与保留目录中即使同名也保留不同路径。 |
| `scribe_id`、`label_source` | 使用后续研究的书手文件夹类别，逐图保留提交号和原始路径。对照原论文 11 类拼写及后续 CSV，只归一了大小写变体 Cheng WU → Cheng Wu。类别表示已有的学术归属。 |
| `source_split`、`official_split` | 前者保存后续历史文件夹 train/test。缺少与王等完整官方清单逐图对应的证据，因此所有 `official_split` 留空。 |
| `character_id`、`manuscript_id`、`slip_id`、`source_group` | 全部未知。用代表作命名的书手目录或文件名中的汉字前缀无法证明单张图的具体篇目，数字后缀也没有对应释字的证据。每名书手可核实的独立篇目数、简数均未知。 |
| `original_image_id`、`is_augmented` | 全部未知。原论文描述灰度反转、旋转、裁剪与加噪，无逐文件标记能判断该历史子集哪些是增强前的原图。因此无法还原增强前后计数。 |
| `sha256`、尺寸、模式、灰度范围、双极性 pHash | 由本地文件和实际像素计算。模型输入由图像提取，标签和路径仅供监督、分组、取样与追溯。 |

清单覆盖所有 3,379 张有效图，每行一张。97 个空文件单列在恢复清单并保留空内容的 SHA256。数据可由固定提交重新提取，取回时核对旧文件内容，防止误覆盖。[逐图元数据](../data/processed/metadata.parquet) · [字段缺失统计](image_audit/summary.json) · [恢复脚本](../bambooscribe/recover.py)

## 重复、图像质量与可能的捷径

全体 SHA256 均唯一。将图片缩放至 32×32，取二维 DCT 的 8×8 低频区域，以中位数构造 64 位 pHash。对正常灰度和灰度反转分别查询，汉明距离不超过 4 记为候选边。9 条边形成 9 个二元组，共得到 3,370 个连通分量。候选全部在同一书手类别内，8 组位于历史目录同一侧，1 组跨两侧。跨侧组属于 Feng Xu Zhi Ming，两张的轮廓与局部断笔位置高度相似。另有笔画少、形态相近的组合，视觉上难以确认是否来自同一底图。建模时保守隔离候选组。此检测可能漏掉偏移、旋转、裁剪和更强形变。[候选边](image_audit/duplicate_candidates.csv) · [九组实图](image_audit/duplicate_candidates.png) · [划分与排除记录](../splits/archive_pilot/protocol.json)

全部图像为 224×224 的 RGB PNG，全部三个颜色通道逐像素相等。固定种子 42，每类抽五张人工查看，可见一些图背景纯白、笔迹边缘锐利，另一些留有浅灰底、断笔或纹理。取每图最外圈亮度中位数为指标，低于 250/255 的比例在 **Shi Fa 为 300/482，Bie Gua 为 8/14，另外九类合计为 0/2,883**。原料处理与目录类别存在关联。背景负对照和不同来源的图片检验直接关系到模型解释。[随机样图](image_audit/contact_sheet.png) · [样图行列对照](image_audit/contact_sheet_key.csv) · [逐类质量统计](image_audit/quality_by_scribe.csv)

### 前景外接框复核

为检验统一尺寸造成的图案大小/边距变化，另对灰度图用 Otsu 分割，以边缘亮度中位数判断极性，移除面积小于最大墨迹连通域 0.5%（最少 3 像素）的分量。按墨迹外接框裁切，等比缩至最长边 60 像素，居中于 64×64 的黑底画布，再二值化。对规范化掩膜分别计算 SHA256 和 pHash。原图元数据未作改写。

3,379 张均生成有效前景。未出现完全相同的规范化掩膜，pHash 汉明距离 ≤4 找到 40 条候选边，涉及 66 张图。3 条也在原始整图筛查内，37 条为新增。用独立的形态检查（交并比 ≥0.80、墨迹面积比 ≥0.80、外接框宽高比之比 ≥0.85）选出 4 条轮廓较一致的边。按第一版划分，其中 2 条横跨训练/测试。若考虑全部 40 条候选，18 条横跨两个实际使用的集合。另有一条跨书手的复杂字形高度相似，也可能反映两人写同一字。检查全部 40 组，薄厚笔、灰底和外框差异使部分候选难以判真。两个外形相近的单字并不足以唯一确认图像血缘。最终划分将整图筛查和前景筛查的全部候选边合并为连通分量，包含未通过形态检查的候选，再按分量拆分。共排除 57 张（历史两侧重叠 29、同候选组冗余 26、跨书手冲突 2），实际训练 1,441、验证 363、测试 1,518。可检索的候选图像均在切分前隔离。完整候选列表保留检测值及第一版划分。[逐对检测量](image_audit/foreground_candidates.csv) · [40 组原图核对](image_audit/foreground_review_1.png)

原论文图 8 中有 3 个底图各 4 个已知增强版本，可作漏检示例。依据画格裁出样本，整图双极性 pHash 找到 0/12。前景规范化找到 6/12（全部灰度反转与噪声版本。裁剪和旋转各漏检 3/3）。这 12 对为出版图例，没有加入数据集。结果说明即便隔离了命中的候选，仍不能证明增强底图完全隔离。[整图检测](image_audit/figure8_phash.csv) · [前景检测](image_audit/figure8_foreground.csv) · [原论文图 8](https://www.nature.com/articles/s40494-026-02416-8/figures/8)

## 实验可行性

- 可执行同一历史子集内的监督 SVM、KISSME、仅背景负对照和训练集难例取样，固定图像切分后再生成成对标签。验证和测试图的原始裁切与增强血缘仍未知。
- 暂缓需要可靠释字和独立来源的四格困难测试、内容投影、跨篇目或跨简泛化检验，以及王等原阈值下的完整协议复现。单字裁图分数不能用作历史人物身份的直接证明。[外部协议核对](protocol_review.md)

## 复算

在工程根目录中，`python -m bambooscribe.audit --check-sources` 更新可用性探测并取回已固定版本的仓库说明。`python -m bambooscribe.recover` 取回后续历史子集并生成带来源的 `data/raw/labels.csv`。依次运行下面的命令，即可核对像素、生成 Parquet 清单、近重复候选、类别图及质量表。

```bash
python -m bambooscribe.audit --labels data/raw/labels.csv
python -m bambooscribe.audit_figures
```

若后续取得完整原包，可用同一导入器，CSV 的 `path` 相对于 `data/raw/`，最少需有 `path,scribe_id`。依据档案明确标明增强状态为 `true` 或 `false`。未知时留空。可在取得原始映射后补入篇目、简号、释字和底图标识，并在 `label_source` 中给出来源。
