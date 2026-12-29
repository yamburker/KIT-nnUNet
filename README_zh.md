# KIT 超声视频病灶与针体联合分割

[English](README.md) · [完整训练指南](docs/TRAINING.md) · [版本验证记录](docs/VALIDATION.md) · [Apache 2.0 许可证](LICENSE)

本仓库基于 nnU-Net v2.7.0，提供 KIT 网络、从头训练和预训练初始化两种 Trainer、两阶段图像预训练代码，以及逐帧和逐视频评估工具。研究场景为穿刺前病灶与可见针体在图像上互不重叠的超声视频。

## 视频演示

这段颈部淋巴结穿刺视频以 2 倍速播放。左侧为人工标注，右侧为 KIT 预测。橙色标示病灶，绿色标示可见针体。

[![颈部淋巴结穿刺超声视频，左右对照展示针体接近病灶的过程，下方显示逐帧 Dice 分数。](docs/assets/kit-demo.webp)](https://raw.githubusercontent.com/yamburker/KIT-nnUNet/main/docs/assets/Supplementary_Video_1_Demo_2x.mp4)

[补充视频 1 · 原分辨率 MP4](https://raw.githubusercontent.com/yamburker/KIT-nnUNet/main/docs/assets/Supplementary_Video_1_Demo_2x.mp4) · 1080p · 11.5 秒 · 9.2 MiB

**演示说明**　为便于展示，人工移除了预测画面左上角的一处病灶假阳性叠加区域。视频中的所有 Dice 分数均使用未经编辑的全图预测结果计算。

## 选择权重

| 权重压缩包 | 视频训练前的初始化方式 | 训练入口 |
|---|---|---|
| `KIT-scratch-v1.0.0.zip` | 全网络随机初始化 | `nnUNetTrainerKIT` |
| `KIT-pretrained-v1.0.0.zip` | OpenUS-49 掩码重建后进行二分类图像分割，再将同一轮编码器和解码器迁移到视频模型 | `nnUNetTrainerKITPretrained` |

两份权重都已完成 USGP 视频训练，可以直接预测。模型参数量均为 **17,678,092**。每个权重包保留独立的模型说明、推理配置、校验值和许可证。公开权重仅用于加载模型，恢复原训练进度需要本地完整训练检查点。

## 安装与推理

在解压得到的 `KIT-nnUNet` 目录内运行。建议使用全新的 Python 3.10 或更高版本环境，按显卡环境先安装 PyTorch。仓库自带 `nnunetv2`，请避免在同一环境混装另一个 nnU-Net。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

使用整合包时，两个模型已在 `models/` 目录下。若单独下载源码和权重，在项目根目录解压所需的那一份。例如使用预训练版时，运行以下命令。

```bash
unzip -n ../KIT-pretrained-v1.0.0.zip
python -m nnunetv2.verify_kit models/pretrained
```

输入为单通道 NIfTI 视频，如 `imagesTs/clip001_0000.nii.gz`。使用 SimpleITK 读取后应为按时间排序的 `[T,H,W]`，三个轴的间距均设为 1。每段视频使用一个文件。具体写法见[数据格式](docs/TRAINING.md#video-data)。

```bash
nnUNetv2_predict_from_modelfolder -m models/pretrained -f 0 \
  -chk checkpoint_best.pth -i imagesTs -o outputs/pretrained \
  --disable_tta -npp 0 -nps 0
```

预测结果位于 `outputs/pretrained/clip001.nii.gz`，标签 0 为背景、1 为病灶、2 为可见针体。换成随机初始化版时，同时改用 `models/scratch` 和 `outputs/scratch`。CPU 推理追加 `-device cpu`。示例采用串行预处理与导出，并关闭镜像增强以避免时间反转。不同滑窗会重新初始化时序状态。

## 训练与评估

先按[训练指南](docs/TRAINING.md)设置三个 nnU-Net 路径、准备训练数据并划分患者。两组都使用 `3d_fullres` 管理视频片段，网络内部逐帧执行二维卷积。KIT 插入 E5、E6、E7，状态通道分别为 32、64、128。E5、E6 的增强特征同时传给后续编码器和对应的跳跃连接，E7 的增强特征作为解码器输入。

- **从头训练**可直接使用 `nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainerKIT`。
- **预训练初始化**需要依次完成[图像掩码重建和二分类分割](docs/TRAINING.md#pretrained-initialization)。将 `KIT_SPATIAL_CHECKPOINT` 指向二分类阶段完成时的 `stage2_latest.pt`，再执行 `nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainerKITPretrained`。KIT 和三分类头从随机权重开始，随后全网络微调。

两组都使用 16 × 256 × 256 的视频片段、每批 6 段视频、初始学习率 0.01，训练 1,000 轮。损失由交叉熵、前景 Dice 和 0.2 倍针体 soft-clDice 组成。最后一项仅在有针体标注像素的帧上计算。

若测试集下设 `imagesTs` 和 `labelsTs`，参考掩码为 `labelsTs/clip001.nii.gz`，可直接运行评估。

```bash
kit-evaluate --model models/pretrained --test-dataset-root /data/usgp-test \
  --cohort Internal --disable-tta --save-segmentations \
  --table-aggregation video_macro --std-ddof 0 --output outputs/eval-pretrained
```

输出包括逐帧、逐视频 CSV、JSON 汇总和 LaTeX 表格行。默认按视频等权汇总，报告总体标准差。对同一类别，预测与真值均为空的帧默认跳过，只有一方为空时计 0。标注缺失需要在评估前另行识别。

## 使用范围与授权

KIT 代码与两份发布权重均采用 [Apache License 2.0](LICENSE)，保留 [nnU-Net 上游许可证](LICENSE-nnUNet)和 [NOTICE](NOTICE)。数据集及第三方依赖的权利另行确定。仓库不包含患者资料、临床影像、原始病例清单或中间预训练权重。

合成样本用于检查程序功能，临床性能需另行验证。针体分割掩码本身无法确定针尖定位精度或导航安全性。
