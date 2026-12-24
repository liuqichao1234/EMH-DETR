# EMH-DETR

**Edge-Guided Multi-Scale Hybrid Attention DETR for Small-Object Detection in Medical Microscopic Images**

[中文说明](README.zh-CN.md)

EMH-DETR adapts RT-DETR for detecting small, slender Mycobacterium tuberculosis (MTB) instances in sputum smear microscopy images, with additional evaluation on CBC and BCCD blood cell datasets.

## Method

- **MSAE:** multi-scale feature extraction with spatial attention and Sobel edge guidance.
- **HAM:** hybrid local attention and global feature modeling.
- **HMSF:** high-resolution feature integration and multi-scale fusion.

## Code

```text
ultralytics/
├── nn/modules/block.py                         # Custom modules
└── cfg/models/rtdetr/
    ├── rtdetr-r18.yaml                         # ResNet18 baseline
    └── rtdetr-MSAE-HAM-ASF.yaml                 # Proposed model configuration
```

## Results

TB dataset results reported in the manuscript:

| Precision | Recall | mAP@50 | mAP@50:95 |
| ---: | ---: | ---: | ---: |
| 94.2% | 88.1% | 93.9% | 51.2% |

These results have not been reproduced from this source snapshot.

## Experimental settings

The manuscript reports training from scratch for 400 epochs at 640 × 640 resolution, using AdamW with a constant learning rate of 0.0001, betas (0.9, 0.999), weight decay 0.0001, batch size 6, and 12 data-loading workers. Random seeds are 0, 42, and 2024. Inference speed is measured using PyTorch FP32 on an NVIDIA RTX 4090 D (24 GB), without TensorRT or FP16 acceleration.

## Usage requirements

This repository currently contains a partial source release and cannot run independently. Integration requires:

- The matching complete Ultralytics codebase, dependency versions, custom module exports, and model parser changes.
- The `Zoom_cat`, `ScalSeq`, and `Add` implementations referenced by the model YAML.
- Training and evaluation scripts, dataset configurations, and fixed dataset splits.

Datasets and trained weights are not included. Both model YAMLs contain `nc: 80`; configure the class count consistently with the dataset (TB: 1; CBC/BCCD: 3). The exact compatible software environment remains to be confirmed.

## Acknowledgements and license

This project is based on Ultralytics. The supplied upstream-derived files identify AGPL-3.0 as their license; their original copyright and license headers are retained. The matching upstream license text and third-party notices still need to be included in this release.
