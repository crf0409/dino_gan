# -*- coding: utf-8 -*-
"""
dino_backbone.py
DINOv3 特征提取器模块 - 作为端到端训练的backbone
"""

import os
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms.functional as TF


# ImageNet 标准化参数
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 支持的模型及其权重文件
MODEL_FILES = {
    "dinov3_vits14": "dinov3_vits14_pretrain.pth",
    "dinov3_vitb14": "dinov3_vitb14_pretrain.pth",
    "dinov3_vitl14": "dinov3_vitl14_pretrain.pth",
    "dinov3_vitg14": "dinov3_vitg14_pretrain.pth",
    "dinov3_vits16plus": "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
}

# 模型输出维度
MODEL_DIMS = {
    "dinov3_vits14": 384,
    "dinov3_vitb14": 768,
    "dinov3_vitl14": 1024,
    "dinov3_vitg14": 1536,
    "dinov3_vits16plus": 384,
}


class DinoBackbone(nn.Module):
    """
    DINOv3 Backbone 模块
    用于提取图像的patch-level特征
    """
    def __init__(
        self,
        model_name="dinov3_vits16plus",
        dinov3_repo="/home/siton02/md0/crf/dino_gan/dinov3-main",
        weights_dir="/home/siton02/md0/crf/dino_gan/dino_model/models",
        freeze=True,
        device="cuda:0"
    ):
        super().__init__()
        self.model_name = model_name
        self.freeze = freeze
        self.device = device

        # 获取patch_size
        if "14" in model_name:
            self.patch_size = 14
        else:
            self.patch_size = 16

        # 获取输出维度
        self.out_channels = MODEL_DIMS.get(model_name, 768)

        # 加载DINO模型
        self.dino = self._load_dino_model(dinov3_repo, weights_dir, model_name)

        if freeze:
            self._freeze_backbone()

    def _load_dino_model(self, repo_path, weights_dir, model_name):
        """加载DINO模型"""
        model = torch.hub.load(
            repo_or_dir=repo_path,
            model=model_name,
            source="local",
            pretrained=False
        )

        weight_file = MODEL_FILES.get(model_name)
        if weight_file is None:
            raise ValueError(f"Unknown model: {model_name}")

        weight_path = os.path.join(weights_dir, weight_file)
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(f"Weight file not found: {weight_path}")

        state_dict = torch.load(weight_path, map_location=self.device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        return model

    def _freeze_backbone(self):
        """冻结backbone参数"""
        for param in self.dino.parameters():
            param.requires_grad = False

    def forward(self, x):
        """
        前向传播
        Args:
            x: (B, 3, H, W) 已归一化的图像张量
        Returns:
            feats: (B, C, Hp, Wp) patch-level特征
        """
        B, _, H, W = x.shape
        Hp = H // self.patch_size
        Wp = W // self.patch_size

        with torch.set_grad_enabled(not self.freeze):
            out = self.dino.forward_features(x)
            feats = out["x_norm_patchtokens"]  # (B, Hp*Wp, C)

        # Debug: 打印形状
        # print(f"[DEBUG] Input shape: {x.shape}, feats shape: {feats.shape}")
        # print(f"[DEBUG] Expected Hp={Hp}, Wp={Wp}, patches={Hp*Wp}")

        # (B, Hp*Wp, C) -> (B, C, Hp, Wp)
        # 获取特征维度 - 应该是最后一个维度
        C = feats.shape[-1]  # 特征通道数
        num_patches = feats.shape[1]  # patch数量

        # 验证并重新计算Hp, Wp
        if num_patches != Hp * Wp:
            import math
            # 根据实际patch数量和图像宽高比计算正确的Hp, Wp
            aspect_ratio = W / H
            # Hp * Wp = num_patches, Wp / Hp = aspect_ratio
            # Hp^2 * aspect_ratio = num_patches
            Hp = int(round(math.sqrt(num_patches / aspect_ratio)))
            Wp = num_patches // Hp
            # 修正以确保完全匹配
            while Hp * Wp != num_patches and Hp > 0:
                if Hp * Wp < num_patches:
                    Wp += 1
                else:
                    Hp -= 1
                    Wp = num_patches // Hp

        # 确保 Hp * Wp == num_patches
        assert Hp * Wp == num_patches, f"Hp*Wp={Hp*Wp} != num_patches={num_patches}"

        # 转置并重塑: (B, num_patches, C) -> (B, C, Hp, Wp)
        # feats: (B, num_patches, C)
        feats = feats.permute(0, 2, 1)  # (B, C, num_patches)
        feats = feats.reshape(B, C, Hp, Wp)

        return feats

    def extract_features_from_image(self, img_bgr, image_size=768):
        """
        从BGR图像提取特征（用于推理）
        Args:
            img_bgr: numpy array, BGR格式图像
            image_size: 目标图像大小
        Returns:
            feats: (1, C, Hp, Wp) 特征张量
            (new_h, new_w, Hp, Wp): 尺寸信息
        """
        import cv2

        H0, W0 = img_bgr.shape[:2]

        # 计算resize后的尺寸
        new_h = image_size
        new_w = int(W0 * new_h / H0)
        new_w = (new_w // self.patch_size) * self.patch_size

        Hp = new_h // self.patch_size
        Wp = new_w // self.patch_size

        # 转换为PIL图像并resize
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # resize并转为tensor
        x = TF.to_tensor(TF.resize(pil_img, (new_h, new_w)))
        x = TF.normalize(x, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        x = x.unsqueeze(0).to(self.device)

        # 提取特征
        with torch.no_grad():
            feats = self.forward(x)

        return feats, (new_h, new_w, Hp, Wp)


class DinoWithHead(nn.Module):
    """
    端到端模型：DINO Backbone + 检测/分割头部
    """
    def __init__(
        self,
        head,
        model_name="dinov3_vits16plus",
        dinov3_repo="/home/siton02/md0/crf/dino_gan/dinov3-main",
        weights_dir="/home/siton02/md0/crf/dino_gan/dino_model/models",
        freeze_backbone=True,
        device="cuda:0"
    ):
        super().__init__()

        self.backbone = DinoBackbone(
            model_name=model_name,
            dinov3_repo=dinov3_repo,
            weights_dir=weights_dir,
            freeze=freeze_backbone,
            device=device
        )

        self.head = head
        self.patch_size = self.backbone.patch_size

    def forward(self, x):
        """
        端到端前向传播
        Args:
            x: (B, 3, H, W) 已归一化的图像张量
        Returns:
            det_obj, det_cls, det_box, seg_logit
        """
        feats = self.backbone(x)  # (B, C, Hp, Wp)
        return self.head(feats)


def preprocess_image(img_bgr, image_size, patch_size, device):
    """
    预处理图像用于模型输入
    Args:
        img_bgr: numpy array, BGR格式图像
        image_size: 目标图像高度
        patch_size: patch大小
        device: torch device
    Returns:
        x: (1, 3, H', W') 归一化后的图像张量
        (H0, W0, new_h, new_w, Hp, Wp): 尺寸信息
    """
    import cv2

    H0, W0 = img_bgr.shape[:2]

    # 计算resize后的尺寸
    new_h = image_size
    new_w = int(W0 * new_h / H0)
    new_w = (new_w // patch_size) * patch_size

    Hp = new_h // patch_size
    Wp = new_w // patch_size

    # 转换为PIL图像并resize
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # resize并转为tensor
    x = TF.to_tensor(TF.resize(pil_img, (new_h, new_w)))
    x = TF.normalize(x, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    x = x.unsqueeze(0).to(device)

    return x, (H0, W0, new_h, new_w, Hp, Wp)
