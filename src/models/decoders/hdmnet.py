# -*- coding: utf-8 -*-
"""
HDMNet Decoder
Hierarchical Dense Matching Network for Few-Shot Segmentation (CVPR 2023)

核心组件:
1. CorrelationModule - 相关性匹配模块
2. DecoderBlock - 解码器块
3. HDMNetDecoder - 完整解码器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CorrelationModule(nn.Module):
    """
    相关性匹配模块

    流程:
    1. Query/Support 特征线性投影
    2. 计算余弦相似度
    3. Inverse Softmax 归一化
    4. 与 Value 特征矩阵乘法
    5. 拼接 Prior Mask 并输出投影
    """

    def __init__(self, in_channels, hidden_dim=256, temperature=0.1):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.temperature = temperature

        # 线性投影层
        self.W_q = nn.Linear(in_channels, hidden_dim)
        self.W_k = nn.Linear(in_channels, hidden_dim)
        self.W_v = nn.Linear(in_channels, hidden_dim)
        self.W_o = nn.Linear(hidden_dim + 1, hidden_dim)  # +1 for prior mask

        self._init_weights()

    def _init_weights(self):
        for m in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, query_feat, support_feat, support_mask, prior_mask):
        """
        Args:
            query_feat: (B, C, Hq, Wq) Query 特征
            support_feat: (B, C, Hs, Ws) Support 特征
            support_mask: (B, 1, Hs, Ws) Support 掩码
            prior_mask: (B, 1, Hq, Wq) Prior 掩码

        Returns:
            output: (B, hidden_dim, Hq, Wq) 匹配后的特征
            corr_map: (B, HqWq, HsWs) 相关性图 (用于蒸馏)
        """
        B, C, Hq, Wq = query_feat.shape
        _, _, Hs, Ws = support_feat.shape

        # 1. Flatten: (B, C, H, W) -> (B, HW, C)
        q_flat = query_feat.flatten(2).permute(0, 2, 1)  # (B, HqWq, C)
        s_flat = support_feat.flatten(2).permute(0, 2, 1)  # (B, HsWs, C)

        # 2. Support 特征与掩码 Hadamard 乘积
        s_mask_flat = support_mask.flatten(2).permute(0, 2, 1)  # (B, HsWs, 1)
        s_masked = s_flat * s_mask_flat  # (B, HsWs, C)

        # 3. 线性投影
        Q = self.W_q(q_flat)  # (B, HqWq, D)
        K = self.W_k(s_masked)  # (B, HsWs, D)
        V = self.W_v(s_masked)  # (B, HsWs, D)

        # 4. 余弦相似度
        Q_norm = F.normalize(Q, p=2, dim=-1)
        K_norm = F.normalize(K, p=2, dim=-1)
        corr_map = torch.bmm(Q_norm, K_norm.transpose(1, 2))  # (B, HqWq, HsWs)

        # 5. 温度缩放
        corr_map = corr_map / self.temperature

        # 6. Inverse Softmax (沿 query 轴归一化)
        corr_map_norm = F.softmax(corr_map, dim=1)  # (B, HqWq, HsWs)

        # 7. 与 Value 矩阵乘法
        matched = torch.bmm(corr_map_norm, V)  # (B, HqWq, D)

        # 8. Reshape 回空间维度
        matched = matched.permute(0, 2, 1).view(B, self.hidden_dim, Hq, Wq)

        # 9. 拼接 Prior Mask
        prior_mask_resized = F.interpolate(
            prior_mask, size=(Hq, Wq), mode='bilinear', align_corners=False
        )
        concat_feat = torch.cat([
            matched.flatten(2).permute(0, 2, 1),  # (B, HqWq, D)
            prior_mask_resized.flatten(2).permute(0, 2, 1)  # (B, HqWq, 1)
        ], dim=-1)  # (B, HqWq, D+1)

        # 10. 输出投影
        output = self.W_o(concat_feat)  # (B, HqWq, D)
        output = output.permute(0, 2, 1).view(B, self.hidden_dim, Hq, Wq)

        return output, corr_map


class SelfAttentionBlock(nn.Module):
    """自注意力块"""

    def __init__(self, in_channels, num_heads=8, dropout=0.1):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads

        self.W_q = nn.Linear(in_channels, in_channels)
        self.W_k = nn.Linear(in_channels, in_channels)
        self.W_v = nn.Linear(in_channels, in_channels)
        self.W_o = nn.Linear(in_channels, in_channels)

        self.norm1 = nn.LayerNorm(in_channels)
        self.norm2 = nn.LayerNorm(in_channels)
        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(in_channels, in_channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_channels * 4, in_channels),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W)
        """
        B, C, H, W = x.shape

        # Flatten: (B, C, H, W) -> (B, HW, C)
        x_flat = x.flatten(2).permute(0, 2, 1)

        # Self-Attention
        x_norm = self.norm1(x_flat)
        Q = self.W_q(x_norm).view(B, H*W, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x_norm).view(B, H*W, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x_norm).view(B, H*W, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, H*W, C)
        out = self.W_o(out)
        out = self.dropout(out)

        x_flat = x_flat + out

        # FFN
        x_flat = x_flat + self.ffn(self.norm2(x_flat))

        # Reshape back
        return x_flat.permute(0, 2, 1).view(B, C, H, W)


class Downsample(nn.Module):
    """下采样层 - 空间分辨率减半"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return self.norm(self.conv(x))


class DecoderBlock(nn.Module):
    """
    解码器块

    X'_{l+1} (上一阶段) -> Upsample -> Add X_l -> MLP -> Add (残差) -> X'_l
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 通道对齐
        self.align = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x_l, x_prev_upsampled):
        """
        Args:
            x_l: (B, C, H, W) 当前阶段匹配结果
            x_prev_upsampled: (B, C, H, W) 上一阶段上采样后的结果

        Returns:
            out: (B, C, H, W)
        """
        # Add
        fused = x_l + x_prev_upsampled

        # MLP
        out = self.mlp(fused)

        # 残差连接
        out = out + self.align(x_prev_upsampled)

        return out


class ClassificationHead(nn.Module):
    """分类头 - 输出最终预测掩码"""

    def __init__(self, in_channels, num_classes=2):
        super().__init__()

        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, num_classes, 1)
        )

    def forward(self, x, target_size):
        """
        Args:
            x: (B, C, H, W)
            target_size: (H_out, W_out)

        Returns:
            logits: (B, num_classes, H_out, W_out)
        """
        out = self.head(x)
        out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)
        return out


class HDMNetDecoder(nn.Module):
    """
    HDMNet 解码器

    层级化解耦匹配网络

    架构:
    1. 多阶段 Self-Attention + Downsample
    2. 每阶段一个 Correlation Module
    3. 从粗到细的 Decoder Blocks
    4. Classification Head
    """

    def __init__(
        self,
        in_channels,
        hidden_dim=256,
        num_stages=3,
        temperature=0.1,
        distill_temperature=1.0,
        num_heads=8
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages
        self.temperature = temperature
        self.distill_temperature = distill_temperature

        # 输入投影
        self.input_proj = nn.Conv2d(in_channels, hidden_dim, 1)

        # Self-Attention Blocks + Downsample
        self.sa_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(num_stages):
            self.sa_blocks.append(SelfAttentionBlock(hidden_dim, num_heads))
            if i < num_stages - 1:
                self.downsamples.append(Downsample(hidden_dim, hidden_dim))

        # Correlation Modules (每阶段一个)
        self.corr_modules = nn.ModuleList([
            CorrelationModule(hidden_dim, hidden_dim, temperature)
            for _ in range(num_stages)
        ])

        # Decoder Blocks (从粗到细)
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(hidden_dim, hidden_dim)
            for _ in range(num_stages - 1)
        ])

        # Classification Head
        self.cls_head = ClassificationHead(hidden_dim, num_classes=2)

        # Prior Mask 生成 (简单的 average pooling)
        self.prior_conv = nn.Conv2d(hidden_dim, 1, 1)

    def extract_multi_scale_features(self, feat):
        """
        提取多尺度特征

        Args:
            feat: (B, C, H, W) 输入特征

        Returns:
            feats: list of (B, D, H_l, W_l) 多尺度特征
        """
        feat = self.input_proj(feat)

        feats = []
        x = feat
        for i in range(self.num_stages):
            x = self.sa_blocks[i](x)
            feats.append(x)
            if i < self.num_stages - 1:
                x = self.downsamples[i](x)

        return feats

    def generate_prior_mask(self, support_feat, support_mask):
        """
        生成 Prior Mask

        Args:
            support_feat: (B, C, Hs, Ws)
            support_mask: (B, 1, Hs, Ws)

        Returns:
            prior_mask: (B, 1, Hs, Ws)
        """
        # 简单版本: 使用 support mask 的下采样版本
        return support_mask

    def forward(self, query_feat, support_feat, support_mask, return_corr=False):
        """
        Args:
            query_feat: (B, C, Hq, Wq) Query 特征 (来自 Encoder)
            support_feat: (B, C, Hs, Ws) Support 特征
            support_mask: (B, 1, H, W) Support 掩码 (原始分辨率)
            return_corr: 是否返回相关性图 (用于蒸馏损失)

        Returns:
            pred_mask: (B, 2, H, W) 预测掩码 (2类: 背景/前景)
            corr_maps: list of correlation maps (if return_corr=True)
        """
        B, _, Hq, Wq = query_feat.shape
        _, _, Hs, Ws = support_feat.shape

        # 1. 提取多尺度特征
        query_feats = self.extract_multi_scale_features(query_feat)
        support_feats = self.extract_multi_scale_features(support_feat)

        # 2. 准备多尺度 support mask
        support_masks = []
        for i, qf in enumerate(query_feats):
            _, _, h, w = support_feats[i].shape
            sm = F.interpolate(support_mask.float(), size=(h, w), mode='nearest')
            support_masks.append(sm)

        # 3. 各阶段相关性匹配 (从细到粗)
        matched_feats = []
        corr_maps = []

        # 初始 prior mask
        prior_mask = F.interpolate(support_mask.float(), size=query_feats[0].shape[2:], mode='nearest')

        for i in range(self.num_stages):
            # 当前尺度的 prior mask
            current_prior = F.interpolate(
                prior_mask, size=query_feats[i].shape[2:], mode='bilinear', align_corners=False
            )

            # Correlation Module
            matched, corr = self.corr_modules[i](
                query_feats[i], support_feats[i], support_masks[i], current_prior
            )
            matched_feats.append(matched)
            corr_maps.append(corr)

            # 更新 prior mask (使用匹配结果)
            prior_mask = torch.sigmoid(self.prior_conv(matched))

        # 4. Decoder (从粗到细)
        # 从最粗的尺度开始
        x = matched_feats[-1]

        for i in range(self.num_stages - 2, -1, -1):
            # 上采样
            x_up = F.interpolate(x, size=matched_feats[i].shape[2:], mode='bilinear', align_corners=False)
            # Decoder Block
            x = self.decoder_blocks[self.num_stages - 2 - i](matched_feats[i], x_up)

        # 5. Classification Head
        pred_mask = self.cls_head(x, (Hq * 16, Wq * 16))  # 假设 patch_size=16

        if return_corr:
            return pred_mask, corr_maps
        return pred_mask

    def compute_distillation_loss(self, corr_maps):
        """
        计算相关性蒸馏损失 (KL Divergence)

        从粗粒度相关性图蒸馏到细粒度

        Args:
            corr_maps: list of (B, HqWq, HsWs) 各阶段相关性图

        Returns:
            loss: scalar
        """
        if len(corr_maps) < 2:
            return torch.tensor(0.0, device=corr_maps[0].device)

        total_loss = 0.0

        for i in range(len(corr_maps) - 1):
            # 学生: 当前层 (更细)
            student = corr_maps[i]  # (B, HqWq_i, HsWs_i)
            # 教师: 下一层 (更粗)
            teacher = corr_maps[i + 1]  # (B, HqWq_{i+1}, HsWs_{i+1})

            # 沿 support 维度求均值
            student_avg = student.mean(dim=-1)  # (B, HqWq_i)
            teacher_avg = teacher.mean(dim=-1)  # (B, HqWq_{i+1})

            # 上采样教师到学生尺寸
            B = teacher_avg.shape[0]
            H_s = int(math.sqrt(student_avg.shape[1]))
            H_t = int(math.sqrt(teacher_avg.shape[1]))

            teacher_2d = teacher_avg.view(B, 1, H_t, H_t)
            teacher_up = F.interpolate(teacher_2d, size=(H_s, H_s), mode='bilinear', align_corners=False)
            teacher_up = teacher_up.view(B, -1)

            # Softmax 归一化
            student_prob = F.softmax(student_avg / self.distill_temperature, dim=-1)
            teacher_prob = F.softmax(teacher_up / self.distill_temperature, dim=-1)

            # KL Divergence
            kl_loss = F.kl_div(
                student_prob.log(), teacher_prob, reduction='batchmean'
            )
            total_loss += kl_loss

        return total_loss / (len(corr_maps) - 1)
