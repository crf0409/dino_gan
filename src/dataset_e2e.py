# -*- coding: utf-8 -*-
"""
dataset_e2e.py
端到端数据集类 - 直接从图像文件夹读取，支持YOLO/COCO格式标注
"""

import os
import json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
from pathlib import Path

from .utils import decode_label_bytes, scale_anns_to_resized, rasterize_union_mask

# ImageNet 标准化参数
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


class ImageFolderDataset(Dataset):
    """
    端到端数据集类
    直接从图像文件夹读取，支持YOLO格式标注

    目录结构示例:
    data_root/
    ├── images/
    │   ├── train/
    │   │   ├── image1.jpg
    │   │   └── image2.jpg
    │   └── val/
    │       └── image3.jpg
    └── labels/
        ├── train/
        │   ├── image1.txt  (YOLO格式)
        │   └── image2.txt
        └── val/
            └── image3.txt
    """

    def __init__(
        self,
        images_dir,
        labels_dir=None,
        image_size=768,
        patch_size=16,
        num_classes=1,
        augment=False
    ):
        """
        Args:
            images_dir: 图像文件夹路径
            labels_dir: 标注文件夹路径（YOLO格式.txt文件），如果为None则从images_dir推断
            image_size: 目标图像高度
            patch_size: patch大小
            num_classes: 类别数
            augment: 是否数据增强
        """
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.augment = augment

        # 自动推断labels目录
        if labels_dir is None:
            # 假设目录结构为 .../images/split/ 和 .../labels/split/
            parent = self.images_dir.parent.parent
            split = self.images_dir.name
            self.labels_dir = parent / "labels" / split
            if not self.labels_dir.exists():
                # 尝试同级目录
                self.labels_dir = self.images_dir.parent / "labels"
                if not self.labels_dir.exists():
                    self.labels_dir = None
        else:
            self.labels_dir = Path(labels_dir)

        # 获取所有图像文件
        self.image_files = self._get_image_files()
        print(f"[Dataset] 找到 {len(self.image_files)} 张图像")
        if self.labels_dir:
            print(f"[Dataset] 标注目录: {self.labels_dir}")

    def _get_image_files(self):
        """获取所有图像文件"""
        image_files = []
        for ext in IMAGE_EXTENSIONS:
            image_files.extend(self.images_dir.glob(f"*{ext}"))
            image_files.extend(self.images_dir.glob(f"*{ext.upper()}"))
        return sorted(list(set(image_files)))

    def _load_label(self, image_path):
        """加载对应的标注文件"""
        if self.labels_dir is None:
            return None

        label_path = self.labels_dir / (image_path.stem + ".txt")
        if not label_path.exists():
            return None

        with open(label_path, 'r') as f:
            content = f.read()
        return content.encode('utf-8')

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = self.image_files[idx]

        # 读取图像
        img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"无法读取图像: {image_path}")

        H0, W0 = img_bgr.shape[:2]

        # 计算resize后的尺寸
        new_h = self.image_size
        new_w = int(W0 * new_h / H0)
        new_w = (new_w // self.patch_size) * self.patch_size

        Hp = new_h // self.patch_size
        Wp = new_w // self.patch_size

        # 转换为PIL图像并resize
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # resize并转为tensor
        img_tensor = TF.to_tensor(TF.resize(pil_img, (new_h, new_w)))
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        # 加载并解析标注
        label_bytes = self._load_label(image_path)
        jd0 = decode_label_bytes(label_bytes, H0, W0) if label_bytes else {"width": W0, "height": H0, "anns": []}
        jd = scale_anns_to_resized(jd0, new_h, new_w, H0, W0)
        anns = jd["anns"]

        # 构造语义分割 mask
        seg_mask = rasterize_union_mask(new_h, new_w, anns).astype(np.float32)

        # 构造检测标签 (per-cell)
        stride = self.patch_size
        obj = np.zeros((Hp, Wp, 1), dtype=np.float32)
        cls = np.zeros((Hp, Wp, self.num_classes), dtype=np.float32)
        box = np.zeros((Hp, Wp, 4), dtype=np.float32)

        best_dist = np.ones((Hp, Wp), dtype=np.float32) * 1e9

        for a in anns:
            cid = int(a.get("category_id", 0))
            if "bbox" not in a:
                if a.get("segmentation"):
                    xs = a["segmentation"][0][0::2]
                    ys = a["segmentation"][0][1::2]
                    x1, x2 = min(xs), max(xs)
                    y1, y2 = min(ys), max(ys)
                    bb = [x1, y1, x2 - x1, y2 - y1]
                else:
                    continue
            else:
                bb = a["bbox"]

            x, y, w, h = bb
            cx, cy = x + 0.5 * w, y + 0.5 * h
            gi, gj = int(cy // stride), int(cx // stride)
            if gi < 0 or gj < 0 or gi >= Hp or gj >= Wp:
                continue

            dcx = abs(cx - (gj + 0.5) * stride)
            dcy = abs(cy - (gi + 0.5) * stride)
            dist = dcx + dcy

            if dist < best_dist[gi, gj]:
                best_dist[gi, gj] = dist
                obj[gi, gj, 0] = 1.0
                cls[gi, gj, :] = 0.0
                cid = min(cid, self.num_classes - 1)
                cls[gi, gj, cid] = 1.0
                tx = (cx / stride) - gj
                ty = (cy / stride) - gi
                tw = w / stride
                th = h / stride
                box[gi, gj, :] = np.array([tx, ty, tw, th], dtype=np.float32)

        # 数据增强（水平翻转）
        if self.augment and np.random.rand() < 0.5:
            img_tensor = torch.flip(img_tensor, dims=[2])  # 水平翻转
            obj = obj[:, ::-1, :].copy()
            cls = cls[:, ::-1, :].copy()
            box = box[:, ::-1, :].copy()
            box[..., 0] = 1.0 - box[..., 0]
            seg_mask = seg_mask[:, ::-1].copy()

        # 转换为tensor
        obj = torch.from_numpy(obj).permute(2, 0, 1)      # (1, Hp, Wp)
        cls = torch.from_numpy(cls).permute(2, 0, 1)      # (K, Hp, Wp)
        box = torch.from_numpy(box).permute(2, 0, 1)      # (4, Hp, Wp)
        seg_mask = torch.from_numpy(seg_mask).unsqueeze(0)  # (1, H', W')

        aux = torch.tensor([Hp, Wp, new_h, new_w, stride], dtype=torch.float32)

        # 保存原始图像用于可视化
        img_resized = cv2.resize(img_bgr, (new_w, new_h))

        return {
            'image': img_tensor,        # (3, H', W') 归一化后的图像
            'obj': obj,
            'cls': cls,
            'box': box,
            'seg_mask': seg_mask,
            'aux': aux,
            'key': image_path.stem,
            'img_resized': img_resized  # 用于可视化
        }


class COCODataset(Dataset):
    """
    COCO格式数据集
    支持COCO JSON格式标注
    """

    def __init__(
        self,
        images_dir,
        ann_file,
        image_size=768,
        patch_size=16,
        num_classes=1,
        augment=False
    ):
        """
        Args:
            images_dir: 图像文件夹路径
            ann_file: COCO格式标注JSON文件路径
            image_size: 目标图像高度
            patch_size: patch大小
            num_classes: 类别数
            augment: 是否数据增强
        """
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.augment = augment

        # 加载COCO标注
        with open(ann_file, 'r') as f:
            self.coco = json.load(f)

        # 构建索引
        self.images = {img['id']: img for img in self.coco['images']}
        self.img_to_anns = {}
        for ann in self.coco.get('annotations', []):
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

        self.image_ids = list(self.images.keys())
        print(f"[Dataset] 加载了 {len(self.image_ids)} 张COCO图像")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        anns = self.img_to_anns.get(img_id, [])

        # 读取图像
        image_path = self.images_dir / img_info['file_name']
        img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"无法读取图像: {image_path}")

        H0, W0 = img_bgr.shape[:2]

        # 计算resize后的尺寸
        new_h = self.image_size
        new_w = int(W0 * new_h / H0)
        new_w = (new_w // self.patch_size) * self.patch_size

        Hp = new_h // self.patch_size
        Wp = new_w // self.patch_size

        # 转换为PIL图像并resize
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        img_tensor = TF.to_tensor(TF.resize(pil_img, (new_h, new_w)))
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        # 转换标注格式
        jd = {"width": W0, "height": H0, "anns": []}
        for ann in anns:
            a = {"category_id": ann.get('category_id', 0)}
            if 'bbox' in ann:
                a['bbox'] = ann['bbox']  # COCO格式: [x, y, w, h]
            if 'segmentation' in ann:
                a['segmentation'] = ann['segmentation']
            jd['anns'].append(a)

        jd = scale_anns_to_resized(jd, new_h, new_w, H0, W0)

        # 构造语义分割 mask
        seg_mask = rasterize_union_mask(new_h, new_w, jd["anns"]).astype(np.float32)

        # 构造检测标签 (per-cell)
        stride = self.patch_size
        obj = np.zeros((Hp, Wp, 1), dtype=np.float32)
        cls = np.zeros((Hp, Wp, self.num_classes), dtype=np.float32)
        box = np.zeros((Hp, Wp, 4), dtype=np.float32)

        best_dist = np.ones((Hp, Wp), dtype=np.float32) * 1e9

        for a in jd["anns"]:
            cid = int(a.get("category_id", 0))
            if "bbox" not in a:
                if a.get("segmentation"):
                    xs = a["segmentation"][0][0::2]
                    ys = a["segmentation"][0][1::2]
                    x1, x2 = min(xs), max(xs)
                    y1, y2 = min(ys), max(ys)
                    bb = [x1, y1, x2 - x1, y2 - y1]
                else:
                    continue
            else:
                bb = a["bbox"]

            x, y, w, h = bb
            cx, cy = x + 0.5 * w, y + 0.5 * h
            gi, gj = int(cy // stride), int(cx // stride)
            if gi < 0 or gj < 0 or gi >= Hp or gj >= Wp:
                continue

            dcx = abs(cx - (gj + 0.5) * stride)
            dcy = abs(cy - (gi + 0.5) * stride)
            dist = dcx + dcy

            if dist < best_dist[gi, gj]:
                best_dist[gi, gj] = dist
                obj[gi, gj, 0] = 1.0
                cls[gi, gj, :] = 0.0
                cid = min(cid, self.num_classes - 1)
                cls[gi, gj, cid] = 1.0
                tx = (cx / stride) - gj
                ty = (cy / stride) - gi
                tw = w / stride
                th = h / stride
                box[gi, gj, :] = np.array([tx, ty, tw, th], dtype=np.float32)

        # 数据增强
        if self.augment and np.random.rand() < 0.5:
            img_tensor = torch.flip(img_tensor, dims=[2])
            obj = obj[:, ::-1, :].copy()
            cls = cls[:, ::-1, :].copy()
            box = box[:, ::-1, :].copy()
            box[..., 0] = 1.0 - box[..., 0]
            seg_mask = seg_mask[:, ::-1].copy()

        obj = torch.from_numpy(obj).permute(2, 0, 1)
        cls = torch.from_numpy(cls).permute(2, 0, 1)
        box = torch.from_numpy(box).permute(2, 0, 1)
        seg_mask = torch.from_numpy(seg_mask).unsqueeze(0)

        aux = torch.tensor([Hp, Wp, new_h, new_w, stride], dtype=torch.float32)
        img_resized = cv2.resize(img_bgr, (new_w, new_h))

        return {
            'image': img_tensor,
            'obj': obj,
            'cls': cls,
            'box': box,
            'seg_mask': seg_mask,
            'aux': aux,
            'key': img_info['file_name'],
            'img_resized': img_resized
        }


class VOCSegmentationDataset(Dataset):
    """
    Pascal VOC 分割数据集
    支持VOC格式的语义分割标注

    目录结构:
    VOCdevkit/
    └── VOC2012/
        ├── JPEGImages/
        ├── SegmentationClass/  (语义分割标注PNG)
        ├── SegmentationObject/ (实例分割标注PNG)
        └── ImageSets/
            └── Segmentation/
                ├── train.txt
                └── val.txt
    """

    # VOC类别名称
    VOC_CLASSES = [
        'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
        'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog',
        'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa',
        'train', 'tvmonitor'
    ]

    def __init__(
        self,
        voc_root,
        split='train',
        image_size=768,
        patch_size=16,
        num_classes=21,
        ignore_index=255,
        augment=False,
        binary_mode=False
    ):
        """
        Args:
            voc_root: VOCdevkit/VOC2012 目录路径
            split: 'train', 'val', 或 'trainval'
            image_size: 目标图像高度
            patch_size: patch大小
            num_classes: 类别数 (VOC为21，包含背景)
            ignore_index: 忽略的标签值 (VOC为255)
            augment: 是否数据增强
            binary_mode: 是否为二分类模式（前景/背景）
        """
        self.voc_root = Path(voc_root)
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.augment = augment
        self.binary_mode = binary_mode

        # 路径
        self.images_dir = self.voc_root / "JPEGImages"
        self.masks_dir = self.voc_root / "SegmentationClass"
        split_file = self.voc_root / "ImageSets" / "Segmentation" / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        # 读取图像列表
        with open(split_file, 'r') as f:
            self.image_ids = [line.strip() for line in f if line.strip()]

        print(f"[VOC Dataset] Split: {split}, 样本数: {len(self.image_ids)}")
        print(f"[VOC Dataset] 类别数: {num_classes}, 二分类模式: {binary_mode}")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        # 读取图像
        image_path = self.images_dir / f"{image_id}.jpg"
        img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"无法读取图像: {image_path}")

        H0, W0 = img_bgr.shape[:2]

        # 读取分割mask
        mask_path = self.masks_dir / f"{image_id}.png"
        mask_pil = Image.open(mask_path)
        mask = np.array(mask_pil, dtype=np.int32)

        # 计算resize后的尺寸
        new_h = self.image_size
        new_w = int(W0 * new_h / H0)
        new_w = (new_w // self.patch_size) * self.patch_size

        Hp = new_h // self.patch_size
        Wp = new_w // self.patch_size

        # 转换为PIL图像并resize
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # resize图像
        img_tensor = TF.to_tensor(TF.resize(pil_img, (new_h, new_w)))
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        # resize mask (使用最近邻插值)
        mask_resized = cv2.resize(mask.astype(np.uint8), (new_w, new_h),
                                  interpolation=cv2.INTER_NEAREST)

        # 构造语义分割 mask
        if self.binary_mode:
            # 二分类：背景(0) vs 前景(1-20)
            seg_mask = ((mask_resized > 0) & (mask_resized < self.ignore_index)).astype(np.float32)
        else:
            seg_mask = mask_resized.astype(np.float32)

        # 构造检测标签 (基于连通区域)
        stride = self.patch_size
        obj = np.zeros((Hp, Wp, 1), dtype=np.float32)
        cls = np.zeros((Hp, Wp, self.num_classes if not self.binary_mode else 1), dtype=np.float32)
        box = np.zeros((Hp, Wp, 4), dtype=np.float32)

        # 对每个类别找连通区域作为目标
        best_dist = np.ones((Hp, Wp), dtype=np.float32) * 1e9

        if self.binary_mode:
            # 二分类模式：找所有前景物体
            fg_mask = ((mask_resized > 0) & (mask_resized < self.ignore_index)).astype(np.uint8)
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                if cv2.contourArea(contour) < 100:  # 过滤太小的区域
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                cx, cy = x + 0.5 * w, y + 0.5 * h
                gi, gj = int(cy // stride), int(cx // stride)

                if gi < 0 or gj < 0 or gi >= Hp or gj >= Wp:
                    continue

                dcx = abs(cx - (gj + 0.5) * stride)
                dcy = abs(cy - (gi + 0.5) * stride)
                dist = dcx + dcy

                if dist < best_dist[gi, gj]:
                    best_dist[gi, gj] = dist
                    obj[gi, gj, 0] = 1.0
                    cls[gi, gj, 0] = 1.0
                    tx = (cx / stride) - gj
                    ty = (cy / stride) - gi
                    tw = w / stride
                    th = h / stride
                    box[gi, gj, :] = np.array([tx, ty, tw, th], dtype=np.float32)
        else:
            # 多分类模式：对每个类别单独处理
            for cid in range(1, self.num_classes):  # 跳过背景
                class_mask = (mask_resized == cid).astype(np.uint8)
                if class_mask.sum() == 0:
                    continue

                contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for contour in contours:
                    if cv2.contourArea(contour) < 100:
                        continue

                    x, y, w, h = cv2.boundingRect(contour)
                    cx, cy = x + 0.5 * w, y + 0.5 * h
                    gi, gj = int(cy // stride), int(cx // stride)

                    if gi < 0 or gj < 0 or gi >= Hp or gj >= Wp:
                        continue

                    dcx = abs(cx - (gj + 0.5) * stride)
                    dcy = abs(cy - (gi + 0.5) * stride)
                    dist = dcx + dcy

                    if dist < best_dist[gi, gj]:
                        best_dist[gi, gj] = dist
                        obj[gi, gj, 0] = 1.0
                        cls[gi, gj, :] = 0.0
                        cls[gi, gj, cid] = 1.0
                        tx = (cx / stride) - gj
                        ty = (cy / stride) - gi
                        tw = w / stride
                        th = h / stride
                        box[gi, gj, :] = np.array([tx, ty, tw, th], dtype=np.float32)

        # 数据增强
        if self.augment and np.random.rand() < 0.5:
            img_tensor = torch.flip(img_tensor, dims=[2])
            obj = obj[:, ::-1, :].copy()
            cls = cls[:, ::-1, :].copy()
            box = box[:, ::-1, :].copy()
            box[..., 0] = 1.0 - box[..., 0]
            seg_mask = seg_mask[:, ::-1].copy()

        # 转换为tensor
        obj = torch.from_numpy(obj).permute(2, 0, 1)
        cls = torch.from_numpy(cls).permute(2, 0, 1)
        box = torch.from_numpy(box).permute(2, 0, 1)

        # 对于二分类，seg_mask是 (H, W) 的0/1 mask
        # 对于多分类，seg_mask是 (H, W) 的类别索引
        if self.binary_mode:
            seg_mask = torch.from_numpy(seg_mask).unsqueeze(0)  # (1, H', W')
        else:
            seg_mask = torch.from_numpy(seg_mask).long()  # (H', W')

        aux = torch.tensor([Hp, Wp, new_h, new_w, stride], dtype=torch.float32)
        img_resized = cv2.resize(img_bgr, (new_w, new_h))

        return {
            'image': img_tensor,
            'obj': obj,
            'cls': cls,
            'box': box,
            'seg_mask': seg_mask,
            'aux': aux,
            'key': image_id,
            'img_resized': img_resized
        }


def infer_num_classes_from_folder(labels_dir):
    """从YOLO标注文件夹推断类别数"""
    labels_dir = Path(labels_dir)
    max_cid = 0

    for label_file in labels_dir.glob("*.txt"):
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    try:
                        cid = int(float(parts[0]))
                        max_cid = max(max_cid, cid)
                    except:
                        pass

    return max_cid + 1
