# BambooID · MDR-Net 复现实验（Windows）

[下载 BambooID-MDR.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/mdr-chubs-v1/BambooID-MDR.zip) · [SHA256](https://github.com/zhnderwanderer/BambooScribe/releases/download/mdr-chubs-v1/BambooID-MDR.zip.sha256)

## 给运行者

1. Windows 10/11 x64，建议 16 GB 内存、15 GB 可用磁盘。接通电源，保持开盖唤醒，退出占显存的游戏。下载上方 ZIP，全部解压到独立短路径，别覆盖上次的孪生网络目录。
2. 双击 **run.bat**，或把下段发给 Codex。首次下载数 GB 的 Python 和 CUDA 版 PyTorch 依赖，装在本目录的 .runtime。无须管理员权限。程序会打印显卡信息、种子、轮次和当前种子剩余训练时间估计。进度保存在 MDR.log。看到 1050 也可以继续，程序依据 CUDA 能力和实际试跑决定精度、批量。
3. 等到 **DONE**，只需把 **BambooID-MDR-K1-results.zip** 发回组内。包含 3 份权重，约 300 MB。脚本不会自动上传。中断后在原目录重开同一个入口，勿同时开启多个训练窗口。

### 复制给 Windows Codex

> 从 https://github.com/zhnderwanderer/BambooScribe/releases/download/mdr-chubs-v1/BambooID-MDR.zip 下载实验包，同时下载同一 URL 末尾加 .sha256 的校验文件，核验 SHA256 后解压到新建短路径。同版本若已解压并有训练进度，请复用原目录。阅读 README.md，在解压根目录执行 cmd.exe /d /c "run.bat --no-pause"。允许在本目录安装独立环境。显卡显示 1050 也照常执行，以 CUDA 实测为准，别改显卡名称或驱动，禁止回退到 CPU。只跑 K=1，不启动 long-K200.bat。监看 MDR.log 和进程直至完成，中断后从同目录续跑，排查网络或依赖问题时不要改训练配置。验证 BambooID-MDR-K1-results.zip 中 42、123、2026 三个目录各有 best.pt、100 轮 history.json、metrics.json、1200 行验证预测和 2400 行测试预测（不含表头）。报告 summary.json 中两种评分的平均准确率、AUC、实际 micro 和 ZIP 绝对路径。不要自行上传或发送文件。

## 训练规模与恢复

| 入口 | 每轮采样图数 | 每轮更新批数 | 3 个种子合计批数 | 输出 |
|---|---:|---:|---:|---|
| run.bat | 10,528 | 165 | 49,500 | BambooID-MDR-K1-results.zip |
| long-K200.bat | 2,105,600 | 32,900 | 9,870,000 | BambooID-MDR-K200-results.zip |

第二个入口是单独的长跑实验。请先按常规训练实测速率估算耗时。两档的输出目录和断点分开，各自从头训练，均为 100 轮 × 3 个种子。常规每轮存档，长跑额外每 500 步存档。重新启动只从本机自己生成的断点恢复，勿使用他人提供的运行目录。已完成的种子会核对校验值并跳过。

- CUDA 不可用时检查 NVIDIA 驱动与 nvidia-smi 的输出。程序不会根据名称拒绝运行。第一次用实际前后向和 AdamW 更新尝试 64、32、16、8，显存不足才减小单次批量。有效批量为 64（尾批除外），梯度累积时 BatchNorm 使用实际小批量统计量。恢复时沿用首次选定值。若运行中显存不足，先关闭其他 GPU 程序再续跑。
- 已经安装好环境时，可单独执行以下两项检查。两项均不产生正式成绩。

```powershell
.\.runtime\venv\Scripts\python.exe -m mdr4060.run --mode verify
.\.runtime\venv\Scripts\python.exe -m mdr4060.run --mode smoke
```

## 实验口径

本项目根据 [Cui 等人 CVIDL 2026 论文](https://ieeexplore.ieee.org/document/11637434) 第 III、IV 节和图 2–4 独立实现，未取得作者代码、权重和原始划分。以 [CHUBS-15k v1](https://github.com/zhnderwanderer/BambooScribe/blob/main/BambooScribe/gpu4060/BUILD.md) 的篇目推定标签做同数据比较。字图按简分组，训练、验证、测试分别为 10,528、2,236、2,236 张。11 个候选书手都出现在训练集。清单和原始图的 SHA256 与上次发布包一致。

- 输入 RGB 直接缩放至 224×224，随机仿射和擦除。ResNeXt-50 32×4d 从头训练。Layer 2、3 分支插入 DS-ECA。三个分支各做全局平均池化和 512 维投影，路由层 1536→128→BN→ReLU→3→Softmax，按图加权求和再 L2 归一化。ArcFace 使用每张训练图的类别，AdamW 学习率 0.0002，权重衰减 0.0001，余弦退火下限 0.000001，AMP。沿用上次 Windows 包的 PyTorch 2.10.0+cu126，原文为 2.8.0。
- **实现假设**。正文写最大与平均池化，图 3 两路都标为 GAP。按正文用最大与均值相加，再做局部一维卷积和 Sigmoid。卷积核宽 5、初始化、增强幅度、ArcFace 间隔 0.25 弧度、缩放 20 和验证打分为本项目选择。未引入额外 DINOv2 特征。
- **采样假设**。论文在三元组空间讨论 K=200，未明确最终 ArcFace 的采样实现。常规版每轮将训练图随机遍历一次。长跑版将每轮扩展为 200 次独立乱序遍历，重新增强，按单图类别训练。它只检验一种扩大采样预算的解释，未复刻作者的三元组采样器。不得把常规版标成 K=200。
- 主评分用向量余弦。每个种子只在固定 1,200 个验证对上选择轮次与阈值，按均衡准确率、AUC、较早轮次依次选择。另用同一份权重计算 11 类匹配分布内积，单独用验证集选阈值。测试对固定为同手、异手各 1,200 对。报告三个种子的均值。禁止将本实验成绩直接解释为对原文 95.67% 的复核。

维护者在仓库的 BambooScribe 子目录运行 `python -m mdr4060.pack <上次解压的bundle目录>` 制包。数据授权和来源见包内 LICENSE-CHUBS.txt、NOTICE.txt。
