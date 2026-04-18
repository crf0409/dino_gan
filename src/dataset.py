# -*- coding: utf-8 -*-
"""
dataset.py
PyTorch版本的数据集类
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import (
    resize_rule, decode_label_bytes, scale_anns_to_resized, rasterize_union_mask
)


class DinoNPZDataset(Dataset):
    """
    从 *_dino_dataset.npz 读取样本
    输出:
      feats_2d: (C, Hp, Wp)
      targets: dict{obj, cls, box, seg_mask}
    """
    def __init__(self, npz_path, image_size=768, patch_size=16, num_classes=1, augment=False):
        self.data = np.load(npz_path, allow_pickle=False)
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.augment = augment

        # 解析样本列表
        self.keys = sorted([k[:-9] for k in self.data.files if k.endswith("_features")])

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        feats = self.data[f"{key}_features"]              # (HW, C)
        H0, W0, _ = self.data[f"{key}_image_hw"]          # 原图尺寸
        label_bytes = self.data[f"{key}_label_bytes"]

        # 还原 2D 网格
        new_h, new_w, Hp, Wp = resize_rule(H0, W0, self.image_size, self.patch_size)
        C = feats.shape[-1]
        feats2d = feats.reshape(Hp, Wp, C).astype(np.float32)

        # 解析并缩放标注
        jd0 = decode_label_bytes(label_bytes, H0, W0)
        jd = scale_anns_to_resized(jd0, new_h, new_w, H0, W0)
        anns = jd["anns"]

        # 构造语义分割 mask（前景并集）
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

        # 数据增强
        if self.augment and np.random.rand() < 0.5:
            feats2d = feats2d[:, ::-1, :].copy()
            obj = obj[:, ::-1, :].copy()
            cls = cls[:, ::-1, :].copy()
            box = box[:, ::-1, :].copy()
            box[..., 0] = 1.0 - box[..., 0]
            seg_mask = seg_mask[:, ::-1].copy()

        # 转换为 PyTorch tensor
        # 特征: (Hp, Wp, C) -> (C, Hp, Wp)
        feats2d = torch.from_numpy(feats2d).permute(2, 0, 1)
        obj = torch.from_numpy(obj).permute(2, 0, 1)      # (1, Hp, Wp)
        cls = torch.from_numpy(cls).permute(2, 0, 1)      # (K, Hp, Wp)
        box = torch.from_numpy(box).permute(2, 0, 1)      # (4, Hp, Wp)
        seg_mask = torch.from_numpy(seg_mask).unsqueeze(0)  # (1, H', W')

        aux = torch.tensor([Hp, Wp, new_h, new_w, stride], dtype=torch.float32)

        return {
            'feats': feats2d,
            'obj': obj,
            'cls': cls,
            'box': box,
            'seg_mask': seg_mask,
            'aux': aux,
            'key': key
        }


def collate_fn_single(batch):
    """
    自定义 collate 函数，用于单样本批处理（batch_size=1）
    因为不同图像可能有不同的 Wp，所以默认使用 batch_size=1
    """
    assert len(batch) == 1, "This collate function only supports batch_size=1"
    return batch[0]


def collate_fn_batch(batch):
    """
    自定义 collate 函数，用于批处理
    只有当所有样本具有相同的 Hp 和 Wp 时才能使用
    """
    feats = torch.stack([item['feats'] for item in batch])
    obj = torch.stack([item['obj'] for item in batch])
    cls = torch.stack([item['cls'] for item in batch])
    box = torch.stack([item['box'] for item in batch])
    seg_mask = torch.stack([item['seg_mask'] for item in batch])
    aux = torch.stack([item['aux'] for item in batch])
    keys = [item['key'] for item in batch]

    return {
        'feats': feats,
        'obj': obj,
        'cls': cls,
        'box': box,
        'seg_mask': seg_mask,
        'aux': aux,
        'key': keys
    }
