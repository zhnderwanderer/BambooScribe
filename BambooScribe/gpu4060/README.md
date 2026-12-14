# BambooID · 4060 Laptop 实验包

## 只想跑实验

Windows 10/11 x64，NVIDIA 独显，接好电源，保持联网、开盖和唤醒。建议 16 GB 内存，磁盘预留 15 GB。无需自行装 Python 或 CUDA Toolkit。首次安装会从 GitHub、PyPI 和 PyTorch 官方源下载依赖，其中 PyTorch 约 2.6 GB。

1. 下载 [BambooID-4060.zip](https://github.com/zhnderwanderer/BambooScribe/releases/download/chubs15k-v1/BambooID-4060.zip)，选“全部解压”，建议放到短路径。不要下 GitHub 自动生成的 Source code。
2. 双击解压目录最外层的 **run.bat**。看到显卡名和 Seed 后等待，窗口中每 100 个批次会更新进度。首次下载可能较久。中断后再双击同一文件，会复用已完成的结果和最近一轮的训练存档。
3. 等到显示 **DONE**，把旁边的 **BambooID-results.zip** 发给组员。无需回传数据、.runtime 或整个文件夹。程序不会自动上传任何文件。

## 交给 Codex

将这段文字复制给 Windows 上的 Codex。

> 请下载 https://github.com/zhnderwanderer/BambooScribe/releases/download/chubs15k-v1/BambooID-4060.zip 和同地址后缀 .sha256 的校验文件，核对 SHA256 后解压到新建的短路径目录。若已有同版本未完成的目录，请复用它。阅读 README.md，检查 nvidia-smi，在解压根目录执行 cmd.exe /d /c "run.bat --no-pause"，允许在项目目录安装独立运行环境。保持任务运行，观察日志，等训练和评估全部结束。遇到网络或安装失败可以排查重试，不要改数据划分、模型或指标，不要退回 CPU 训练孪生网络。最后检查 BambooID-results.zip 内有两个模型各三个种子的 metrics.json 和 test.csv，每份测试预测 2400 行，报告两模型平均准确率、AUC 和压缩包绝对路径。不要上传或发送文件。

## 如果卡住了

- 首次下载依赖时请检查 GitHub、PyPI 和 download-r2.pytorch.org 的网络连接。脚本只在本目录创建 .runtime 和 output，不需要管理员权限。环境损坏时可重命名 .runtime 后重试，保留 output。
- 报 CUDA unavailable 时先检查 nvidia-smi 和 NVIDIA 驱动，脚本不会用 CPU 替代 GPU 训练。出现显存不足时先关闭游戏和其他占用显存的程序。仍然不足可在新解压目录完成安装后用下方命令调小 batch。不同 batch 的结果必须另行注明，不能混合断点。
- 如手工运行，先从解压根目录启动 run.bat。终端无人值守用 cmd.exe /d /c "run.bat --no-pause"。可在 PowerShell 中用下列命令单独诊断。

```powershell
.\.runtime\venv\Scripts\python.exe -m gpu4060.run --mode verify
.\.runtime\venv\Scripts\python.exe -m gpu4060.run --mode smoke
.\.runtime\venv\Scripts\python.exe -m gpu4060.run --batch 16
```

verify 核验数据，smoke 只做 CPU 单步检查。两者都不会生成正式成绩。

## 实验范围

这是篇目级推定的 **CHUBS-15k 试验集**。筛除空白、重复、背面编号及部分异常图，按 [Wang 表 2](https://www.nature.com/articles/s40494-026-02416-8/tables/2)的 11 类比例抽样。单字仍可能残损、出自校改者或有归属争议。没有原作者逐图标签或原论文测试对。请勿将结果写作原始数据复现，也不能用与旧集的分差证明模型改进。

- 以篇目标识与简号组成的键分组，按书手分层。训练、验证、测试分别为 10,528、2,236、2,236 张。同一简组不跨集合，同篇可跨集合。背景、同篇风格及近重复仍可能影响模型。全部类别在训练时可见。
- 两模型共享训练配对种子 42、123、2026，每个 15,000 对，验证集 1,200 对、测试集 2,400 对，正负各半。每份清单内无重复无序对。只在验证集选择阈值。报告三个种子均值。
- 按原论文图示重建的 MobileNetV3+ & SE 共用编码器，从头训练，Adam、学习率 0.001、margin 0.6、每批 32 对，最少 5 轮最多 12 轮，耐心值 3。支持时用 CUDA BF16 训练，验证和测试用 FP32。
- 原项目选定的 SVM 使用已冻结的 DINOv2-small 图像特征和轮廓直方图。在此包中直接加载逐图特征，训练同手关系投影和 RBF-SVM。用五折交叉拟合，同时移出两个端点，使用余弦和重叠度。无须下载 DINO 权重。线性岭回归根据矩阵大小选择原始或对偶形式。SVM 在 CPU 上运行。
- 压缩包内含结果汇总、预测、验证阈值、各轮记录和孪生网络最佳权重。仅从自己运行的目录恢复断点。来源和许可见 NOTICE.txt、LICENSE-CHUBS.txt。详细依据见[仓库说明](https://github.com/zhnderwanderer/BambooScribe/tree/main/BambooScribe/gpu4060/BUILD.md)。
