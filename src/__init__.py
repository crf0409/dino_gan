# -*- coding: utf-8 -*-
"""
pytorch_code
PyTorch版本的DINO特征检测/分割训练代码

模块:
- models.py: 模型定义 (PatchAnchorHead)
- dino_backbone.py: DINO特征提取器 (DinoBackbone, DinoWithHead)
- dataset.py: NPZ数据集类 (DinoNPZDataset)
- dataset_e2e.py: 端到端数据集类 (ImageFolderDataset, COCODataset)
- losses.py: 损失函数 (sigmoid_focal_loss, iou_loss, bce_dice_loss)
- train.py: NPZ特征训练脚本
- train_e2e.py: 端到端训练脚本 (推荐)
- infer.py: NPZ推理脚本
- infer_e2e.py: 端到端推理脚本 (推荐)
- utils.py: 工具函数

================================================================================
使用示例
================================================================================

【推荐】端到端训练 (从图像文件夹直接训练):
-----------------------------------------
CUDA_VISIBLE_DEVICES=0 python -m pytorch_code.train_e2e \\
  --train_images 'dataset/images/train' \\
  --train_labels 'dataset/labels/train' \\
  --valid_images 'dataset/images/val' \\
  --valid_labels 'dataset/labels/val' \\
  --model_name dinov3_vits16plus \\
  --image_size 768 \\
  --epochs 50 \\
  --lr 1e-3 \\
  --augment \\
  --save_path model_e2e.pth

端到端推理 (单张图像):
---------------------
python -m pytorch_code.infer_e2e \\
  --image test.jpg \\
  --weights model_e2e.pth \\
  --output result.png

端到端推理 (文件夹批量):
-----------------------
python -m pytorch_code.infer_e2e \\
  --images_dir dataset/images/val \\
  --labels_dir dataset/labels/val \\
  --weights model_e2e.pth \\
  --save_dir runs/infer_e2e

兼容旧版NPZ格式:
---------------
# 训练
python -m pytorch_code.train_e2e \\
  --train_npz 'path/to/train_dino_dataset.npz' \\
  --valid_npz 'path/to/valid_dino_dataset.npz' \\
  --epochs 50

# 推理
python -m pytorch_code.infer_e2e \\
  --npz 'path/to/valid_dino_dataset.npz' \\
  --weights model_e2e.pth

================================================================================
目录结构要求 (YOLO格式)
================================================================================

data_root/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   └── val/
│       └── image3.jpg
└── labels/
    ├── train/
    │   ├── image1.txt  (YOLO格式: class cx cy w h [polygon])
    │   └── image2.txt
    └── val/
        └── image3.txt

YOLO标注格式示例:
0 0.5 0.5 0.3 0.4              # 类别 中心x 中心y 宽 高 (归一化)
0 0.5 0.5 0.3 0.4 0.1 0.2 ...  # 带polygon分割
"""

from .models import PatchAnchorHead, decode_boxes
from .dino_backbone import DinoBackbone, DinoWithHead, preprocess_image, MODEL_DIMS, MODEL_FILES
from .dataset import DinoNPZDataset, collate_fn_single, collate_fn_batch
from .dataset_e2e import ImageFolderDataset, COCODataset, infer_num_classes_from_folder
from .losses import sigmoid_focal_loss, iou_loss_xywh, bce_dice_loss, CombinedLoss
from .utils import (
    resize_rule, decode_label_bytes, scale_anns_to_resized,
    rasterize_union_mask, bbox_iou_xyxy, infer_num_classes
)

__all__ = [
    # Models
    'PatchAnchorHead',
    'decode_boxes',
    'DinoBackbone',
    'DinoWithHead',
    'preprocess_image',
    'MODEL_DIMS',
    'MODEL_FILES',
    # Datasets
    'DinoNPZDataset',
    'ImageFolderDataset',
    'COCODataset',
    'collate_fn_single',
    'collate_fn_batch',
    'infer_num_classes_from_folder',
    # Losses
    'sigmoid_focal_loss',
    'iou_loss_xywh',
    'bce_dice_loss',
    'CombinedLoss',
    # Utils
    'resize_rule',
    'decode_label_bytes',
    'scale_anns_to_resized',
    'rasterize_union_mask',
    'bbox_iou_xyxy',
    'infer_num_classes',
]
