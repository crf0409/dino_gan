# -*- coding: utf-8 -*-
"""
models.py
PyTorch版本的模型定义
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """卷积块：Conv2D + ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x))


class PatchAnchorHead(nn.Module):
    """
    检测/分割头部网络
    输入: (B, C, Hp, Wp) - DINO特征
    输出:
      det_obj: (B, 1, Hp, Wp)
      det_cls: (B, K, Hp, Wp)
      det_box: (B, 4, Hp, Wp)  # (tx,ty,tw,th), 单位为 cell
      seg_logit: (B, 1, H', W')  # 语义分割(前景)
    """
    def __init__(self, in_channels, num_classes=1, patch_size=16, ch=256):
        super().__init__()
        self.num_classes = num_classes
        self.patch_size = patch_size

        # Shared stem
        self.stem = nn.Sequential(
            ConvBlock(in_channels, ch, 3, 1),
            ConvBlock(ch, ch, 3, 1)
        )

        # Detection head
        self.head_det = nn.Sequential(
            ConvBlock(ch, ch, 3, 1),
            ConvBlock(ch, ch, 3, 1)
        )
        self.det_obj = nn.Conv2d(ch, 1, 1, padding=0)
        self.det_cls = nn.Conv2d(ch, num_classes, 1, padding=0)
        self.det_box = nn.Conv2d(ch, 4, 1, padding=0)

        # Segmentation head (upsample: 2x * 4 = 16x for patch_size=16)
        self.head_seg = nn.Sequential(
            ConvBlock(ch, ch, 3, 1),
            nn.ConvTranspose2d(ch, ch // 2, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ConvBlock(ch // 2, ch // 2, 3, 1),
            nn.ConvTranspose2d(ch // 2, ch // 4, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ConvBlock(ch // 4, ch // 4, 3, 1),
            nn.ConvTranspose2d(ch // 4, ch // 8, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ConvBlock(ch // 8, ch // 8, 3, 1),
            nn.ConvTranspose2d(ch // 8, ch // 8, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 8, 1, 1, padding=0)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: (B, C, Hp, Wp) DINO特征 (已经是标准的BCHW格式)
        Returns:
            det_obj: (B, 1, Hp, Wp)
            det_cls: (B, K, Hp, Wp)
            det_box: (B, 4, Hp, Wp)
            seg_logit: (B, 1, H', W')
        """
        # 输入已经是标准的 (B, C, Hp, Wp) 格式，无需转换
        s = self.stem(x)

        # Detection branch
        d = self.head_det(s)
        det_obj = self.det_obj(d)
        det_cls = self.det_cls(d)
        det_box = self.det_box(d)

        # Segmentation branch
        seg_logit = self.head_seg(s)

        return det_obj, det_cls, det_box, seg_logit


def decode_boxes(det_box, stride, Hp, Wp, device):
    """
    将检测框预测解码为绝对像素坐标
    Args:
        det_box: (B, 4, Hp, Wp) 或 (Hp, Wp, 4)
        stride: patch size
        Hp, Wp: 特征图大小
        device: torch device
    Returns:
        boxes: (B, 4, Hp, Wp) 或 (Hp, Wp, 4) as (cx, cy, w, h) in pixels
    """
    if det_box.dim() == 3:  # (Hp, Wp, 4)
        tx, ty, tw, th = det_box[..., 0], det_box[..., 1], det_box[..., 2], det_box[..., 3]
        grid_y = torch.arange(Hp, dtype=torch.float32, device=device).view(-1, 1)
        grid_x = torch.arange(Wp, dtype=torch.float32, device=device).view(1, -1)
        gx = grid_x.expand(Hp, Wp)
        gy = grid_y.expand(Hp, Wp)

        cx = (torch.sigmoid(tx) + gx) * stride
        cy = (torch.sigmoid(ty) + gy) * stride
        w = torch.clamp(F.softplus(tw), min=0.1) * stride
        h = torch.clamp(F.softplus(th), min=0.1) * stride

        return torch.stack([cx, cy, w, h], dim=-1)

    elif det_box.dim() == 4:  # (B, 4, Hp, Wp)
        B = det_box.shape[0]
        tx, ty, tw, th = det_box[:, 0], det_box[:, 1], det_box[:, 2], det_box[:, 3]

        grid_y = torch.arange(Hp, dtype=torch.float32, device=device).view(1, -1, 1)
        grid_x = torch.arange(Wp, dtype=torch.float32, device=device).view(1, 1, -1)
        gx = grid_x.expand(B, Hp, Wp)
        gy = grid_y.expand(B, Hp, Wp)

        cx = (torch.sigmoid(tx) + gx) * stride
        cy = (torch.sigmoid(ty) + gy) * stride
        w = torch.clamp(F.softplus(tw), min=0.1) * stride
        h = torch.clamp(F.softplus(th), min=0.1) * stride

        return torch.stack([cx, cy, w, h], dim=1)  # (B, 4, Hp, Wp)

    else:
        raise ValueError(f"Unsupported det_box shape: {det_box.shape}")
