# 正式答辩稿的构建记录

[已导出的 PowerPoint 文件](../../reports/基于度量学习的清华简书手鉴别_答辩.pptx)含原生表格、图表、讲者备注和参考来源，可直接打开编辑。[讲人话版](../../reports/基于度量学习的清华简书手鉴别_答辩_讲人话版.pptx)是另一个文件，未使用这份脚本生成。

本目录保留正式版的版面、图表数据和三人讲稿。归档时移除了机器专用路径，替换了备注排版辅助函数。生成环境使用 Node.js、`@oai/artifact-tool` 2.8.259、Python 和 openpyxl。需要能够使用该 Node.js 依赖的环境，仓库未附运行库。

在一个空工作目录里依次运行以下脚本，路径按仓库所在位置调整。

1. `python <脚本目录>/prepare_media.py` 从仓库中的案例字图和正式版 PPTX 读取八张配图，写入工作目录的 `media`。其余图版出处见讲者备注。
2. `node <脚本目录>/builder.mjs --check` 核对各页文字、讲稿、表格和图表数据。去掉 `--check` 后会导出 `candidate.pptx`。
3. `python <脚本目录>/workbooks.py` 整理图表的嵌入数据表，写出 `formatted.pptx`。脚本不会修改仓库中的原稿。
