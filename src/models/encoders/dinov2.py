# -*- coding: utf-8 -*-
"""
DINOv2 Encoder for Few-Shot Segmentation
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2Encoder(nn.Module):
    """
    DINOv2 ViT Encoder

    从多个 Transformer 层提取特征
    """

    def __init__(
        self,
        model_name='dinov2_vits14',
        dinov2_repo='/home/siton02/md0/crf/dino_gan/dinov3-main',
        weights_dir='/home/siton02/md0/crf/dino_gan/dino_model/models',
        freeze=True,
        output_layers=None
    ):
        super().__init__()

        self.model_name = model_name
        self.freeze = freeze

        # 模型配置
        self.model_configs = {
            'dinov2_vits14': {'dim': 384, 'patch_size': 14, 'num_layers': 12},
            'dinov2_vitb14': {'dim': 768, 'patch_size': 14, 'num_layers': 12},
            'dinov2_vitl14': {'dim': 1024, 'patch_size': 14, 'num_layers': 24},
            'dinov3_vits16plus': {'dim': 384, 'patch_size': 16, 'num_layers': 12},
            'dinov3_vitb16': {'dim': 768, 'patch_size': 16, 'num_layers': 12},
        }

        if model_name not in self.model_configs:
            raise ValueError(f"Unknown model: {model_name}")

        config = self.model_configs[model_name]
        self.embed_dim = config['dim']
        self.patch_size = config['patch_size']
        self.num_layers = config['num_layers']

        # 默认输出层 (均匀分布, 0-indexed)
        # 注意: get_intermediate_layers 接受的是层索引 (0-based)
        if output_layers is None:
            # 只取最后一层特征 (简化版本)
            self.output_layers = [self.num_layers - 1]  # 最后一层
        else:
            self.output_layers = output_layers

        # 输出层数量
        self.n_output_layers = len(self.output_layers)

        # 加载模型
        self.dino = self._load_model(dinov2_repo, weights_dir)

        if freeze:
            self._freeze()

        # 输出通道数 (每层相同)
        self.out_channels = [self.embed_dim] * len(self.output_layers)

    def _load_model(self, repo_path, weights_dir):
        """加载 DINO 模型"""
        # 权重文件映射
        weight_files = {
            'dinov2_vits14': 'dinov2_vits14_pretrain.pth',
            'dinov2_vitb14': 'dinov2_vitb14_pretrain.pth',
            'dinov2_vitl14': 'dinov2_vitl14_pretrain.pth',
            'dinov3_vits16plus': 'dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth',
            'dinov3_vitb16': 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
        }

        # 从本地加载
        model = torch.hub.load(
            repo_or_dir=repo_path,
            model=self.model_name.replace('dinov2', 'dinov3'),  # 使用 dinov3 repo
            source='local',
            pretrained=False
        )

        # 加载权重
        weight_file = weight_files.get(self.model_name)
        if weight_file:
            weight_path = os.path.join(weights_dir, weight_file)
            if os.path.isfile(weight_path):
                state_dict = torch.load(weight_path, map_location='cpu')
                model.load_state_dict(state_dict, strict=True)
                print(f"[DINOv2] Loaded weights from {weight_path}")

        model.eval()
        return model

    def _freeze(self):
        for param in self.dino.parameters():
            param.requires_grad = False

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) 输入图像

        Returns:
            feats: list of (B, C, H', W') 多尺度特征
        """
        B, _, H, W = x.shape
        Hp = H // self.patch_size
        Wp = W // self.patch_size

        with torch.set_grad_enabled(not self.freeze):
            # 使用 forward_features 获取最终特征
            out = self.dino.forward_features(x)

            # 提取 patch tokens (去掉 CLS token)
            if 'x_norm_patchtokens' in out:
                feat = out['x_norm_patchtokens']  # (B, num_patches, C)
            else:
                feat = out['x_prenorm'][:, 1:]  # 去掉 CLS token

        # (B, num_patches, C) -> (B, C, Hp, Wp)
        feat = feat.permute(0, 2, 1).view(B, self.embed_dim, Hp, Wp)

        return [feat]  # 返回列表以保持接口一致

    def _manual_forward(self, x):
        """手动前向传播以获取中间特征"""
        # Patch embedding
        x = self.dino.patch_embed(x)
        B, N, C = x.shape

        # 添加 CLS token
        cls_token = self.dino.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)

        # 位置编码
        x = x + self.dino.pos_embed

        # Transformer blocks
        intermediate_feats = []
        for i, blk in enumerate(self.dino.blocks):
            x = blk(x)
            # 去掉 CLS token
            feat = x[:, 1:, :]
            intermediate_feats.append(feat)

        return intermediate_feats

    def get_out_channels(self):
        """返回输出通道数"""
        return self.out_channels

    def get_patch_size(self):
        """返回 patch size"""
        return self.patch_size
