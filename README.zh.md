
[English](./README.md)| [Русский](./README.ru.md) | **中文**

face_archive

面向大型照片档案的本地两阶段人脸身份聚类流水线。无需云端，无厂商锁定。


简介

face_archive 用于将大量未标注的照片档案按人物归类。给定一个图像目录，它会检测每一张人脸，为每张人脸构建 512 维嵌入向量，并将它们聚类为视觉身份。随后你可以查看分组结果、为其命名，并导出每个身份的向量（兼容 Arc2Face）或用于调试的符号链接文件夹。

说明：聚类的基本单位是视觉身份，而非生物学意义上的人。同卵双胞胎，以及生成图像中重复出现的人脸，会被归并为同一个身份。这是有意的设计。


核心特性

- 两阶段架构：昂贵且可断点续传的提取阶段（A 阶段）与廉价且可重复运行的分配阶段（B 阶段）。调整阈值后数分钟内即可重新聚类，无需重新检测。
- 质量门控流水线：每张人脸按尺寸、清晰度、姿态和检测置信度评分，并经过单调的质量门（floor、enroll、update）。
- 滞回阈值：T_update 大于 T_match，因此“足以打标”并不意味着“足以更新模板”，从而保护质心免受污染。
- 隔离与延迟重匹配：孤立样本需等待第二次匹配才能成为身份（min_samples）；低质量人脸会被延迟，并在图库成熟后重新匹配。
- 共现约束：基于相似度门控的不可链接规则（允许双胞胎与克隆），并通过受限合并过程修复碎片化。
- 阈值校准：根据共现负样本，为每种数据类型建议 T_merge 与 T_match。
- 按类型配置：为生成图像与真实图像分别设置阈值。
- 兼容 Arc2Face 的导出：每个身份的归一化质心，格式为长度 512 的 float32 向量，附带清单文件。
- ComfyUI 节点：LoadFaceEmbedding 可将导出的向量直接送入 Arc2Face。
- 策略与调用分离：TOML 配置存放很少变动的策略；每次运行的输入（--path、--kind）通过命令行传入。产物存放在 output/ 下，数据库则置于可清理目录之外。


工作原理

流水线分为两个阶段。

A 阶段（extract）扫描输入目录，在 CPU 线程池中解码图像，在 GPU 上运行 InsightFace 的检测与嵌入，对每张人脸进行质量评估，并将所有结果存入可恢复的、采用 WAL 模式的 SQLite 数据库。

B 阶段（assign）读取已存储的向量，执行身份分配（identify、enroll、update），构建共现约束，运行受限合并过程以修复碎片化，最后以延迟重匹配收尾。

结果可以导出为带清单的按身份向量文件，也可以导出为按身份分组的调试用符号链接文件夹。


运行要求

- Python 3.11 或更高版本（使用标准库 tomllib）。
- 建议使用显存不少于 12 GB 的 CUDA GPU（单卡）。也可使用 CPU（device_id = -1）。
- 依赖：numpy、opencv-python、insightface、onnxruntime-gpu、hnswlib。


安装

git clone https://github.com/YOUR_HANDLE/face_archive.git
cd face_archive
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp config.example.toml config.toml
（编辑 config.toml：阈值与输出路径）


快速上手

A 阶段，检测并嵌入新批次（可断点续传）：
python -m face_archive --config config.toml extract --path=/data/batch1 --kind=real

可选，根据共现负样本建议阈值：
python -m face_archive --config config.toml calibrate

B 阶段，对全部数据聚类（可重复运行，开销低）：
python -m face_archive --config config.toml assign

重新生成产物：
python -m face_archive --config config.toml export --clean
python -m face_archive --config config.toml links --clean

或一次性完成：
python -m face_archive --config config.toml all --path=/data/batch1 --kind=real --clean


命令一览

- extract - A 阶段。检测目录并嵌入 SQLite。需要 --path 与 --kind。可恢复。
- calibrate - 根据共现负样本为各类型建议阈值。
- assign - B 阶段。identify、enroll、update，随后是共现、合并与延迟重匹配。
- export - 写出按身份的 .npy 向量与清单。使用 --clean 重新生成。
- links - 按身份创建调试用符号链接。使用 --clean 重新生成。
- all - 依次执行 extract、calibrate、assign、export 与 links。


配置说明

策略存放于 config.toml。完整注释的参考见 config.example.toml。

- engine：模型、GPU 设备、检测尺寸、读取线程池、批大小。
- assignment：min_samples、ANN 参数、合并轮数。
- calibration：分位数、最小样本数、余量。
- output：产物根目录（base）及相对路径。
- quality：全局质量门 floor、enroll 与 update。
- kinds：每种类型的阈值（T_match、T_match_lowq、T_update、T_merge、T_distinct）。


项目结构

- config.example.toml - 完整注释的参考配置
- requirements.txt - Python 依赖
- face_archive/cli.py - 命令行、依赖工厂、编排
- face_archive/config.py - TOML 加载、校验、按类型解析
- face_archive/models.py - 领域数据类与枚举
- face_archive/database.py - SQLite 仓储（WAL，可恢复）
- face_archive/engine.py - InsightFace 适配器与图像读写
- face_archive/ann.py - hnswlib 适配器（upsert、remove、query）
- face_archive/quality.py - 质量门策略
- face_archive/extraction.py - A 阶段流水线
- face_archive/assignment.py - B 阶段：identify、enroll、update、延迟
- face_archive/merging.py - 受限合并过程
- face_archive/analysis.py - 共现与校准
- face_archive/export.py - 向量与符号链接
- face_archive/util.py - 数学与计算机视觉辅助函数
- comfyui_nodes/face_archive_loader/__init__.py - ComfyUI LoadFaceEmbedding 节点


许可证

本项目采用 BSD 3-Clause 许可证发布。详见 LICENSE 文件。


作者

主要作者：s.b.(jcukeng)
共同作者：Qwen（通义千问）——由阿里巴巴集团开发的大型语言模型，与作者共同设计并实现了本项目。


致谢

作者衷心感谢阿里巴巴集团（通义千问团队）以及中国，感谢其免费开放了最先进的人工智能模型，使本项目得以实现。
