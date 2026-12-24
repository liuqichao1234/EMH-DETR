# EMH-DETR

**Edge-Guided Multi-Scale Hybrid Attention DETR for Small-Object Detection in Medical Microscopic Images**

[中文说明](README.zh-CN.md)

This repository contains the supplied custom modules and model configurations associated with the EMH-DETR manuscript by Yuan Xu, Jie Yang, Yi Niu, Wei Ke, and Erli Lyu. The method adapts RT-DETR to detect small, slender Mycobacterium tuberculosis (MTB) instances in sputum smear microscopy images, with additional evaluation on blood cell datasets.

> Release status: partial source release. This snapshot is an integration package for an existing Ultralytics codebase, not a standalone runnable distribution. Reported results below are taken from the supplied manuscript and have not been reproduced from this package.

## Method

- **MSAE (Multi-Scale Attention Edge-guided):** multi-scale convolution branches, spatial self-attention, Sobel edge guidance, and residual feature fusion for slender objects.
- **HAM (Hybrid Attention Module):** multi-group convolutions, directional local attention, global modeling, and feature refinement through two processing paths.
- **HMSF (Hybrid Multi-Scale Fusion):** high-resolution features and cross-scale aggregation using TSF and TS3D in the manuscript.

## Included files

```text
ultralytics/
├── nn/modules/block.py
└── cfg/models/rtdetr/
    ├── rtdetr-r18.yaml
    └── rtdetr-MSAE-HAM-ASF.yaml
```

`block.py` contains MSAE, HAM, SobelEdgeDetector, EdgeAttentionBranch, MGConv, ELA, and HSMSSD, as well as existing Ultralytics block definitions. `rtdetr-r18.yaml` defines the ResNet18 baseline. `rtdetr-MSAE-HAM-ASF.yaml` defines the supplied proposed-model configuration. Notebook checkpoint duplicates from the original archive are omitted.

## Paper results

TB dataset results reported in the manuscript:

| Metric | EMH-DETR |
| --- | ---: |
| Precision | 94.2% |
| Recall | 88.1% |
| mAP@50 | 93.9% |
| mAP@50:95 | 51.2% |

The reported improvements over RT-DETR-ResNet18 are 6.1 and 4.6 percentage points for mAP@50 and mAP@50:95, respectively. These are manuscript results, not measurements from this release.

## Experimental setup reported in the manuscript

| Setting | Value |
| --- | --- |
| OS | Ubuntu 20.04.5 LTS |
| GPU | NVIDIA GeForce RTX 4090 D, 24 GB |
| Python / PyTorch / CUDA | 3.9 / 2.8.0 / 12.8 |
| Training | From scratch, 400 epochs |
| Input size | 640 × 640 |
| Optimizer | AdamW |
| Initial learning rate | 0.0001, constant schedule |
| AdamW betas / weight decay | (0.9, 0.999) / 0.0001 |
| Batch size / workers | 6 / 12 |
| Seeds | 0, 42, 2024 |
| Augmentation | HSV, scaling, translation, horizontal flip |
| Speed measurement | PyTorch FP32; no TensorRT or FP16 |

These settings are transcribed from the manuscript. The exact compatible environment and Ultralytics revision are not supplied. In particular, the reported Python/PyTorch combination needs confirmation against the original training environment before an installation lockfile can be provided.

## Data

- **TB:** 1,265 images, 9,969 annotated instances, one class (MTB), original resolution 1632 × 1224; image-level train/validation/test split of 8:1:1.
- **CBC:** 360 images, 640 × 480; WBC, RBC, and platelets.
- **BCCD:** 364 images, 640 × 480; WBC, RBC, and platelets.

The manuscript describes an image-level 8:2 train/test split for CBC and BCCD. Images, annotations, dataset download instructions, split manifests, and data YAMLs are not included in this archive. Obtain the datasets from their original sources and use the original split lists when available. Both supplied model YAMLs currently contain `nc: 80`; the dataset class count must be configured consistently (TB: 1; CBC/BCCD: 3).

## Integration and reproducibility

Before running this code, the release needs the following original project components:

1. The exact Ultralytics version or commit, its package files, and dependency lockfile. The supplied `block.py` uses relative imports from `.conv` and `.transformer`, and imports `mmengine.model`.
2. Custom module exports and model parser changes, including channel inference and argument handling for MSAE and HAM.
3. Implementations and parser support for `Zoom_cat`, `ScalSeq`, and `Add`, referenced by the proposed-model YAML but absent from this archive. TSF/TS3D are manuscript names; their correspondence to these implementation names must be confirmed from the original project.
4. Training, validation, inference, and timing scripts; dataset YAMLs and split lists; exact optimizer, augmentation, and seed settings; and trained weights if they are to be distributed.

After these components are restored, install the matching complete project in editable mode, validate model construction and a forward pass, then run training/evaluation using the verified project scripts. Replacing `block.py` in an arbitrary current Ultralytics installation is not a validated installation procedure. No runnable command is claimed for this partial snapshot.

The manuscript names its global modeling component GMSSA, while this implementation uses `HSMSSD`. The exact correspondence needs confirmation. The provided HAM path uses spatial 1×1 convolutions and batch normalization without an explicit global-average-pooling/Sigmoid SE gate; do not assume it exactly matches every manuscript description. The proposed YAML retains an S2-derived feature in the fusion path but labels its decoder inputs P3–P5; it should not be described as a four-output detection head without further verification.

## Attribution and manuscript status

The supplied source headers identify Ultralytics code as AGPL-3.0. Preserve those headers and include the matching upstream license and third-party attribution when completing the release. This snapshot does not assign a new license to the authors' additions.

The supplied PDF contains publication-template placeholders, so no verified publication year, DOI, or final journal citation is asserted here. Cite the final published article or verified preprint once those details are available.
