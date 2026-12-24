# EMH-DETR 中文说明

本项目对应论文 **EMH-DETR: Edge-Guided Multi-Scale Hybrid Attention DETR for Small-Object Detection in Medical Microscopic Images**，作者为 Yuan Xu、Jie Yang、Yi Niu、Wei Ke 和 Erli Lyu。

该方法基于 RT-DETR，面向痰涂片显微图像中微小、细长结核分枝杆菌的检测，并在 CBC、BCCD 血细胞数据集上进行了扩展评估。

## 方法组成

- **MSAE：多尺度注意力边缘引导模块。** 结合多尺度卷积、空间自注意力、Sobel 边缘引导与残差融合，增强细长目标的结构表征。
- **HAM：混合注意力模块。** 结合分组卷积、方向性局部注意力和全局建模，改善复杂背景中的特征区分能力。
- **HMSF：混合多尺度融合。** 引入高分辨率浅层信息，并结合论文所述 TSF、TS3D 等结构进行跨尺度聚合。

## 当前代码包

已保留原压缩包中的三个有效源码/配置文件，去除了重复的 `.ipynb_checkpoints`：

| 文件 | 用途 |
| --- | --- |
| `ultralytics/nn/modules/block.py` | MSAE、HAM 及相关模块定义 |
| `ultralytics/cfg/models/rtdetr/rtdetr-r18.yaml` | ResNet18 基线配置 |
| `ultralytics/cfg/models/rtdetr/rtdetr-MSAE-HAM-ASF.yaml` | 所提供的改进模型配置 |

**当前为部分源码发布包，尚不能独立运行。** 不包含完整 Ultralytics 工程、模块注册与解析器修改、训练/评估入口、数据集、划分清单及模型权重。改进 YAML 引用的 `Zoom_cat`、`ScalSeq`、`Add` 在压缩包中没有对应定义。

## 论文报告结果

TB 数据集上的 Precision、Recall、mAP@50、mAP@50:95 分别为 **94.2%、88.1%、93.9%、51.2%**。相比 RT-DETR-ResNet18，后两项分别提高 6.1 和 4.6 个百分点。这些数值来自论文，未使用当前代码包重新训练验证。

论文设置为从零训练 400 epochs，输入 640×640，AdamW，初始学习率 0.0001、恒定学习率，betas=(0.9, 0.999)，weight decay=0.0001，batch size=6，workers=12，随机种子为 0、42、2024。速度测试使用 PyTorch FP32，不使用 TensorRT 或 FP16。完整环境记录见英文 README；论文记录的 Python 3.9 / PyTorch 2.8.0 组合需与原训练环境核对，不能视为已验证的安装组合。

## 数据准备

TB 数据集含 1,265 张图像、9,969 个目标，1 个类别，按图像进行 8:1:1 划分。CBC、BCCD 分别含 360、364 张图像，均包含白细胞、红细胞、血小板三类；论文描述其训练/测试划分为 8:2。当前包未包含数据及下载说明。模型 YAML 中 `nc: 80` 是原始配置值，需与实际数据类别数保持一致。

## 上传前需要补齐

1. 原始 Ultralytics 版本/commit、完整依赖与环境锁定文件。
2. 自定义模块导出、模型解析器的参数和通道处理，以及缺少的融合模块。
3. 可运行的训练、验证、推理和测速脚本，数据配置与固定划分清单。
4. 可发布的权重、训练日志，以及最终论文引用信息。

代码中的 `HSMSSD` 与论文 GMSSA 的对应关系、`Zoom_cat`/`ScalSeq` 与 TSF/TS3D 的对应关系需原项目确认。所提供 HAM 代码没有显式的 GAP/Sigmoid SE 门控，不能直接声称与论文所有描述完全一致。配置使用 S2 浅层信息参与融合，但解码器注释仍为 P3–P5，不能据此称为四输出检测头。

原文件含 Ultralytics AGPL-3.0 标记，应保留原版权标记并在完整发布时补齐对应许可证及第三方说明。本说明没有为新增代码另行指定许可证。PDF 中存在发表模板占位信息，因此暂不填写未经核实的 DOI、发表年份和正式期刊引用。

安装与复现边界的详细说明见 [英文 README](README.md)。
