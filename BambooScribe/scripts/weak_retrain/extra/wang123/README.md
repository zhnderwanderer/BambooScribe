# Wang 孪生网络种子 123 的并行训练

每组结果保存在实验根目录的 wang/<数据集>/123/。本目录只存启动器、日志、等价性核验和汇总。权重按原版验证集平衡准确率选取，并列时比较验证集 AUC。训练最多 12 轮，至少 5 轮，连续 3 轮没有改进即停。每批 32 对，训练使用 BF16，验证和测试使用原版每批 64 图的 FP32 推理。两种测试集共用验证集选定的阈值。

## 运行

在本目录的 PowerShell 中一次运行一个数据集。命令会启动隐藏进程，返回进程号和日志名。待日志出现 DONE train，检查显存余量后再运行下一组。

~~~powershell
.\start.ps1 -Dataset mined
.\start.ps1 -Dataset propagated
.\start.ps1 -Dataset merged
& ..\..\.venv\Scripts\python.exe -B check.py
~~~

启动器通过 runpy 调用原有 wang/train.py。训练器、gpu4060/run.py、网络和指标代码未在磁盘上修改。launch.py 将 PyTorch CUDA 分配器上限设为整卡的 33%，将本进程内请求的 CPU 并行线程数限制为 2。共享显存的实际余量需参考 nvidia-smi，memory.jsonl 中的 gpu_free_mib 是 CUDA 运行时返回的进程视图。训练输出、错误输出分别保存为同名 .log 和 .err 文件。

## 显存调整及等价性

首轮 mined 由 launch.py 使用原始显存缓存路径训练。首轮验证完成后，PyTorch 分配器保留了 2606 MiB，整卡空闲一度只有约 39 MiB。为保障同时运行的 MDR，终止了自身第二轮尚未完成的进程。首轮断点 SHA-256 为 d8bf4a8874ebba79c91d0282b74ef37b3a6d9fee3f6f1403cb6e67e6a7aa7558。随后通过 launch_host.py 读回原版断点中的网络、优化器、历史和最佳模型。原训练器根据种子和轮次生成配对顺序，第二轮由起点重跑。mined 原版 metrics.json 的 seconds 只计重启后训练耗时。各轮完整的训练时间可查 history.json。

launch_host.py 仅在该进程内调整缓存位置和释放时机。原版 pixels 直接在主存生成相同的 uint8 字图。训练和推理调用按原索引从主存取出当前批，然后把原字节传至 CUDA，再调用原版 batch 完成浮点运算和布局转换。验证与测试前后调用 torch.cuda.empty_cache 释放空闲显存。训练批量、推理批量、阈值选择、网络、优化器和数据顺序均沿用原程序。

每组正式训练前，将字图分组，组内调换次序，分别用原版显存索引和主存索引处理并核对设备、数据类型、步长与 FP32 按位结果。检查覆盖全部字图，额外检查 48 张短批、重复索引和单图。结果写入 host_<数据集>.json。此项核验验证输入等价，未进行两次完整训练以比较权重。

## 独立核验

check.py 只在 CPU 上重算结果。它核对数据源与训练输出哈希、种子以外的实验配置、最佳验证轮次、停止条件、配对顺序、验证集阈值和逐对预测。它还用保存的每张图的 10 维向量重算两套测试的负欧氏距离，要求所有分数完全相同。汇总 metrics.json 收录通过检查的每个版本的原始 val、test、shared_test 指标。横向比较时，shared_test 的 2400 对在三组间完全相同，test 随各组变化。
