# EMH-DETR

**面向医学显微图像小目标检测的边缘引导多尺度混合注意力 DETR**

[English](README.md)

本项目对应论文 *EMH-DETR: Edge-Guided Multi-Scale Hybrid Attention DETR for Small-Object Detection in Medical Microscopic Images*。该方法基于 RT-DETR，面向痰涂片显微图像中微小、细长结核分枝杆菌的检测，并在 CBC、BCCD 血细胞数据集上进行了扩展评估。

## 方法组成

- **MSAE：** 结合多尺度特征提取、空间注意力和 Sobel 边缘引导。
- **HAM：** 融合局部注意力与全局特征建模。
- **HMSF：** 结合高分辨率特征与多尺度融合。

## 代码内容

| 文件 | 用途 |
| --- | --- |
| `ultralytics/nn/modules/block.py` | 自定义模块 |
| `ultralytics/cfg/models/rtdetr/rtdetr-r18.yaml` | ResNet18 基线配置 |
| `ultralytics/cfg/models/rtdetr/rtdetr-MSAE-HAM-ASF.yaml` | 改进模型配置 |

## 实验结果

论文报告的 TB 数据集结果：

| Precision | Recall | mAP@50 | mAP@50:95 |
| ---: | ---: | ---: | ---: |
| 94.2% | 88.1% | 93.9% | 51.2% |

上述结果尚未使用当前源码快照重新训练验证。

## 实验设置

论文采用从零训练 400 epochs、输入分辨率 640×640、AdamW 优化器，恒定学习率 0.0001，betas=(0.9, 0.999)，weight decay=0.0001，batch size=6，数据加载 workers=12，随机种子为 0、42、2024。推理速度在 NVIDIA RTX 4090 D（24 GB）上使用 PyTorch FP32 测量，不使用 TensorRT 或 FP16 加速。

## 使用要求

当前为部分源码发布，尚不能独立运行，需要配合以下内容：

- 匹配版本的完整 Ultralytics 工程、依赖版本、自定义模块导出与模型解析器修改。
- 模型 YAML 引用的 `Zoom_cat`、`ScalSeq`、`Add` 模块实现。
- 训练与评估脚本、数据配置及固定数据划分。

仓库未包含数据集和训练权重。两个模型 YAML 当前均为 `nc: 80`，使用时需与数据类别数保持一致（TB：1 类；CBC/BCCD：3 类）。准确的软件运行环境尚待确认。

## 致谢与许可

本项目基于 Ultralytics 开发。所提供的上游衍生文件标注为 AGPL-3.0 许可，已保留原始版权与许可文件头；本仓库尚需补齐对应的上游许可证正文及第三方署名。
