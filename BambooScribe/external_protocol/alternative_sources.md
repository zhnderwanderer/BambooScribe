# 替代来源能否补上清华简图像的出处和释字

**书手标签及像素已从后续研究的历史提交核实。** 其中 3,379 张单字图可以用于书手基线。另有一套可下载的清华简语料 CHUBS 同时给出了单字、篇目和简号，但本次图像交叉核查找到 **0 个精确匹配**。此时不能把该语料的释字或简号移植给书手图。[历史书手图像树](https://github.com/dimiliakop/ScribeVerification/tree/8bfcc7a9f35b9bfc537a5c0041637e1578db2670/data/BambooSlipsDataset) · [书手清单与历史图像的对应结果](../reports/protocol_review.md)

## zgzj1001

Jiang、Xie、Yang、Liu 与 Rennian Wang 的论文给出的规模为 19,042 张原始字图、1,001 个文字类别。图 5 用 `U52FF` 演示字类编码。正式版署名与 Wang 等书手论文不同。Data Availability 明确说明，因知识产权与后续释读工作，数据需向通讯作者申请。本次找到的官方页面未提供可下载的图像包、逐图文件名或与书手图对应的索引。用同一藏品、两个规模数字或 Unicode 字类示意均无法核实某张书手图的出处。[正式论文与数据声明](https://www.nature.com/articles/s40494-026-02740-z#data-availability) · [图 5](https://www.nature.com/articles/s40494-026-02740-z/figures/5)

## CHUBS

THUNLP 作者发布的 `glyphs.zip` 可公开下载。实收 267,877,307 字节，SHA256 为 `2933e7e61f0fd0710acecb7e38388cedced21135b53b5b0ccf917ec6157e0a0b`。全包 102,722 张字符 PNG 中，31,468 张文件名以「清華簡_」开头，覆盖 50 个篇目标识，符合作者公布的清华简数量。字类保存在父目录名，可包含异体、构件描述和括注，不能把每个目录直接换算成一个通行汉字。[作者数据说明](https://github.com/thunlp/Chujian) · [固定版图像包](https://huggingface.co/datasets/chen-yingfa/CHUBS/blob/c32ac9e157bf309255a6d22553fddefbac5212e8/glyphs.zip)

例如 `glyphs/{㫃昜}（陽）/清華簡_01D-保訓_6_01D-06-02.png` 可解码为 85×145 RGB 图，文件名给出篇目以及简内字位。抽查随机种子 42 的 8 张清华简裁图，可见书写笔迹、底纹和亮度不均；论文也说明来源为公开图版的扫描与裁切。相同种子抽查的 8 张后续研究书手图主要为黑字白底，且具有另一套尺寸和命名规则。CHUBS 公开说明将父目录定义为字符标签，无字段将这些图归给 Wang 的 11 位书手。[CHUBS 论文 §3.2](https://arxiv.org/html/2409.01011v1#S3.SS2) · [原作者仓库](https://github.com/thunlp/Chujian)

| 精确比较方式 | 历史书手图 | CHUBS 清华简图 | 共享指纹数 |
|---|---:|---:|---:|
| 整个文件的 SHA256 | 3,379 | 31,468 | 0 |
| 原尺寸灰度像素 | 3,379 | 31,468 | 0 |
| 整图缩放至 128×128 后的灰度像素 | 3,379 | 31,468 | 0 |
| Otsu 前景框裁切后缩放至 128×128 的灰度像素 | 3,379 | 31,234 | 0 |
| 同样前景框内缩放至 128×128 的二值像素 | 3,379 | 31,234 | 0 |

前景比较排除了 234 张没有足够前景、背景或前景框尺寸的图。零共享指纹只说明这些像素比对未建立对应；不同扫描、去噪或重裁可能仍取自同一实物。不能依靠近似字形、相近文件号或篇名来补填书手标签。本次没有将 CHUBS 图像纳入书手训练与测试。复核命令为 `python external_protocol/compare_chubs.py /path/to/glyphs.zip data/raw/followup`。[机器可读结果](chubs_overlap.json) · [精确比较脚本](compare_chubs.py)
