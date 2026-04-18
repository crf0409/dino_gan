# -*- coding: utf-8 -*-
"""
SlowFast V3 Decoder for Few-Shot Segmentation

核心设计思想: 简洁而强大，避免过拟合

关键创新:
1. Dynamic Kernel Generation (DKG): 从support生成动态卷积核
2. Mask-Aware Cross Attention (MACA): mask信息显式融入attention
3. Hierarchical Prototype Alignment (HPA): 多层级原型对齐
4. Adaptive Temperature: 自适应调节softmax温度

对比V2的改进:
- 移除深度监督辅助损失
- 移除不确定性估计模块
- 简化融合策略
- 增强正则化 (更高dropout, GroupNorm)
- 减少参数量 (~15M vs 24M)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class DynamicKernelGenerator(nn.Module):
    """
    动态卷积核生成器 (DKG)

    从support前景特征生成动态卷积核，直接用于query特征匹配
    灵感来自: Dynamic Convolution (CVPR 2020), Kernel Prediction (ICCV 2019)
    """

    def __init__(self, in_channels, hidden_dim=256, kernel_size=3, num_kernels=4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_kernels = num_kernels

        # Support特征聚合
        self.support_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 生成多个动态卷积核
        self.kernel_generator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_kernels * hidden_dim * kernel_size * kernel_size)
        )

        # 核权重预测
        self.weight_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_kernels),
            nn.Softmax(dim=-1)
        )

    def forward(self, support_feat, support_mask):
        """
        Args:
            support_feat: (B, C, H, W)
            support_mask: (B, 1, H, W)
        Returns:
            kernels: (B, D, K, K) 动态卷积核
            prototype: (B, D) 前景原型
        """
        B, C, H, W = support_feat.shape

        # Masked average pooling
        feat_flat = support_feat.flatten(2).permute(0, 2, 1)  # (B, HW, C)
        mask_flat = support_mask.flatten(2).permute(0, 2, 1)  # (B, HW, 1)

        # 前景原型
        mask_sum = mask_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B, 1, 1)
        prototype = (feat_flat * mask_flat).sum(dim=1) / mask_sum.squeeze(-1)  # (B, C)

        # 编码
        encoded = self.support_encoder(prototype)  # (B, D)

        # 生成多个候选核
        all_kernels = self.kernel_generator(encoded)  # (B, num_kernels * D * K * K)
        all_kernels = all_kernels.view(B, self.num_kernels, self.hidden_dim,
                                        self.kernel_size, self.kernel_size)

        # 预测核权重
        kernel_weights = self.weight_predictor(encoded)  # (B, num_kernels)

        # 加权组合核
        kernel_weights = kernel_weights.view(B, self.num_kernels, 1, 1, 1)
        kernels = (all_kernels * kernel_weights).sum(dim=1)  # (B, D, K, K)

        return kernels, encoded


class MaskAwareCrossAttention(nn.Module):
    """
    Mask-Aware Cross Attention (MACA)

    关键创新: 将mask信息显式融入attention计算
    - 使用Inverse Softmax (HDMNet的核心设计)
    - Mask-weighted Key-Value
    - Prior mask integration
    """

    def __init__(self, hidden_dim=256, num_heads=4, temperature=0.1, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.temperature = temperature

        # 投影层
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)

        # Prior mask融合
        self.prior_proj = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # 正则化
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_s = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_feat, support_feat, support_mask, prior_mask=None):
        """
        Args:
            query_feat: (B, D, Hq, Wq)
            support_feat: (B, D, Hs, Ws)
            support_mask: (B, 1, Hs, Ws)
            prior_mask: (B, 1, Hq, Wq) optional
        Returns:
            out: (B, D, Hq, Wq)
            attn: (B, HqWq, HsWs) attention weights
        """
        B, D, Hq, Wq = query_feat.shape
        _, _, Hs, Ws = support_feat.shape

        # Flatten
        q = query_feat.flatten(2).permute(0, 2, 1)  # (B, HqWq, D)
        s = support_feat.flatten(2).permute(0, 2, 1)  # (B, HsWs, D)
        mask = support_mask.flatten(2).permute(0, 2, 1)  # (B, HsWs, 1)

        # Normalize
        q = self.norm_q(q)
        s = self.norm_s(s)

        # Mask-weighted support
        s = s * mask

        # 投影
        Q = self.q_proj(q)  # (B, HqWq, D)
        K = self.k_proj(s)  # (B, HsWs, D)
        V = self.v_proj(s)  # (B, HsWs, D)

        # Multi-head reshape
        Q = Q.view(B, Hq * Wq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Hs * Ws, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Hs * Ws, self.num_heads, self.head_dim).transpose(1, 2)

        # Normalize for cosine similarity
        Q = F.normalize(Q, p=2, dim=-1)
        K = F.normalize(K, p=2, dim=-1)

        # Attention scores
        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.temperature  # (B, heads, HqWq, HsWs)

        # ===== 关键: Inverse Softmax (HDMNet设计) =====
        # 沿query维度归一化，让每个support位置找到最相关的query位置
        attn_inverse = F.softmax(attn, dim=-2)  # (B, heads, HqWq, HsWs)

        # 同时保持标准softmax
        attn_standard = F.softmax(attn, dim=-1)  # (B, heads, HqWq, HsWs)

        # 组合两种attention (dual softmax)
        attn_combined = (attn_inverse + attn_standard) / 2
        attn_combined = self.dropout(attn_combined)

        # Apply attention
        out = torch.matmul(attn_combined, V)  # (B, heads, HqWq, D//heads)
        out = out.transpose(1, 2).contiguous().view(B, Hq * Wq, D)  # (B, HqWq, D)

        # Output projection
        out = self.o_proj(out)
        out = self.dropout(out)

        # Prior mask integration
        if prior_mask is not None:
            prior_flat = F.interpolate(prior_mask, size=(Hq, Wq), mode='bilinear',
                                       align_corners=False).flatten(2).permute(0, 2, 1)
            out = self.prior_proj(torch.cat([out, prior_flat], dim=-1))

        # Reshape
        out = out.permute(0, 2, 1).view(B, D, Hq, Wq)

        # 返回平均attention用于可视化
        attn_mean = attn_combined.mean(dim=1)  # (B, HqWq, HsWs)

        return out, attn_mean


class SlowPathV3(nn.Module):
    """
    Slow Path V3 - 全局语义匹配

    特点:
    - 低分辨率处理，捕捉全局语义
    - 原型引导匹配
    - 轻量级设计
    """

    def __init__(self, hidden_dim=256, num_heads=4, temperature=0.1, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 下采样
        self.downsample = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )

        # Cross attention
        self.cross_attn = MaskAwareCrossAttention(hidden_dim, num_heads, temperature, dropout)

        # 原型匹配增强
        self.proto_enhance = nn.Sequential(
            nn.Conv2d(hidden_dim + 1, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )

        # 上采样恢复
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )

    def forward(self, query_feat, support_feat, support_mask, prior_mask=None, prototype=None):
        """
        Args:
            query_feat: (B, D, H, W)
            support_feat: (B, D, H, W)
            support_mask: (B, 1, H, W)
            prior_mask: (B, 1, H, W)
            prototype: (B, D)
        Returns:
            out: (B, D, H, W)
            attn: attention weights
        """
        B, D, H, W = query_feat.shape

        # 下采样处理
        q_low = self.downsample(query_feat)
        s_low = self.downsample(support_feat)
        mask_low = F.interpolate(support_mask, size=q_low.shape[2:], mode='nearest')
        prior_low = None
        if prior_mask is not None:
            prior_low = F.interpolate(prior_mask, size=q_low.shape[2:], mode='bilinear',
                                      align_corners=False)

        # Cross attention
        out, attn = self.cross_attn(q_low, s_low, mask_low, prior_low)

        # 原型增强
        if prototype is not None:
            # 计算与原型的相似度
            out_flat = out.flatten(2).permute(0, 2, 1)  # (B, hw, D)
            proto_sim = F.cosine_similarity(out_flat, prototype.unsqueeze(1), dim=-1)  # (B, hw)
            proto_sim = proto_sim.view(B, 1, out.shape[2], out.shape[3])
            out = self.proto_enhance(torch.cat([out, proto_sim], dim=1))

        # 上采样恢复
        out = self.upsample(out)

        # 确保尺寸匹配
        if out.shape[2:] != (H, W):
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

        return out, attn


class FastPathV3(nn.Module):
    """
    Fast Path V3 - 局部细节匹配

    特点:
    - 高分辨率处理，捕捉细节结构
    - 动态卷积核匹配
    - 多尺度局部特征
    """

    def __init__(self, hidden_dim=256, temperature=0.1, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature

        # 多尺度局部特征 (深度可分离卷积)
        self.local_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, k, padding=k//2, groups=hidden_dim),
                nn.Conv2d(hidden_dim, hidden_dim // 4, 1),
                nn.GroupNorm(4, hidden_dim // 4),
                nn.GELU()
            ) for k in [3, 5]
        ])

        self.fuse = nn.Sequential(
            nn.Conv2d(hidden_dim // 2, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )

        # 动态卷积应用
        self.pre_conv = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.post_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Prior integration
        self.prior_gate = nn.Sequential(
            nn.Conv2d(hidden_dim + 1, hidden_dim, 3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.Sigmoid()
        )

    def apply_dynamic_conv(self, feat, kernel):
        """
        应用动态卷积核

        Args:
            feat: (B, D, H, W)
            kernel: (B, D, K, K)
        Returns:
            out: (B, D, H, W)
        """
        B, D, H, W = feat.shape
        K = kernel.shape[-1]

        # 逐样本卷积
        feat = feat.view(1, B * D, H, W)
        kernel = kernel.view(B * D, 1, K, K)

        out = F.conv2d(feat, kernel, padding=K//2, groups=B * D)
        out = out.view(B, D, H, W)

        return out

    def forward(self, query_feat, support_feat, support_mask, prior_mask=None, dynamic_kernel=None):
        """
        Args:
            query_feat: (B, D, H, W)
            support_feat: (B, D, H, W)
            support_mask: (B, 1, H, W)
            prior_mask: (B, 1, H, W)
            dynamic_kernel: (B, D, K, K)
        Returns:
            out: (B, D, H, W)
        """
        # 多尺度局部特征
        local_feats = [conv(query_feat) for conv in self.local_convs]
        q_enhanced = self.fuse(torch.cat(local_feats, dim=1))

        # 预处理
        q_pre = self.pre_conv(q_enhanced)

        # 应用动态卷积核
        if dynamic_kernel is not None:
            q_matched = self.apply_dynamic_conv(q_pre, dynamic_kernel)
        else:
            q_matched = q_pre

        # Prior gate
        if prior_mask is not None:
            prior_resized = F.interpolate(prior_mask, size=q_matched.shape[2:],
                                          mode='bilinear', align_corners=False)
            gate = self.prior_gate(torch.cat([q_matched, prior_resized], dim=1))
            q_matched = q_matched * gate

        # 后处理
        out = self.post_conv(q_matched)

        # 残差
        out = out + query_feat

        return out


class SlowFastFusionV3(nn.Module):
    """
    SlowFast融合模块 V3

    简化设计:
    - 移除不确定性估计
    - 使用简单的加权融合
    - 加强正则化
    """

    def __init__(self, hidden_dim=256, dropout=0.2):
        super().__init__()

        # 简单的可学习融合权重
        self.slow_weight = nn.Parameter(torch.ones(1) * 0.5)
        self.fast_weight = nn.Parameter(torch.ones(1) * 0.5)

        # 融合卷积
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )

    def forward(self, slow_feat, fast_feat):
        """
        Args:
            slow_feat: (B, D, H, W)
            fast_feat: (B, D, H, W)
        Returns:
            fused: (B, D, H, W)
        """
        # 归一化权重
        weights = F.softmax(torch.stack([self.slow_weight, self.fast_weight]), dim=0)

        # 加权组合
        weighted = slow_feat * weights[0] + fast_feat * weights[1]

        # 融合
        concat = torch.cat([weighted, slow_feat - fast_feat], dim=1)  # 差异信息
        fused = self.fusion(concat)

        return fused


class PriorMaskPredictor(nn.Module):
    """
    Prior Mask预测器

    从当前特征预测下一阶段的prior mask
    """

    def __init__(self, hidden_dim=256):
        super().__init__()

        self.predictor = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.GroupNorm(4, hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 4, 3, padding=1),
            nn.GroupNorm(4, hidden_dim // 4),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 4, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, feat):
        return self.predictor(feat)


class SlowFastDecoderV3(nn.Module):
    """
    SlowFast Decoder V3

    设计目标: 简洁、高效、泛化能力强

    架构特点:
    1. 动态卷积核生成 - 从support提取匹配核
    2. Mask-Aware交叉注意力 - 显式利用mask信息
    3. 多阶段迭代精化 - Prior mask逐步更新
    4. Slow-Fast双路径 - 全局语义 + 局部细节

    参数量: ~15M (vs V2 24M)
    """

    def __init__(
        self,
        in_channels,
        hidden_dim=256,
        num_stages=3,
        num_heads=4,
        temperature=0.1,
        dropout=0.2
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages

        # 输入投影
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )

        # 动态卷积核生成
        self.kernel_generator = DynamicKernelGenerator(hidden_dim, hidden_dim,
                                                        kernel_size=3, num_kernels=4)

        # 多阶段 SlowFast
        self.slow_paths = nn.ModuleList()
        self.fast_paths = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.prior_predictors = nn.ModuleList()

        for i in range(num_stages):
            self.slow_paths.append(SlowPathV3(hidden_dim, num_heads, temperature, dropout))
            self.fast_paths.append(FastPathV3(hidden_dim, temperature, dropout))
            self.fusions.append(SlowFastFusionV3(hidden_dim, dropout))
            self.prior_predictors.append(PriorMaskPredictor(hidden_dim))

        # 多尺度处理 (简化版)
        self.downsample = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )

        # 解码头
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_dim * num_stages, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.GroupNorm(4, hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, query_feat, support_feat, support_mask, return_corr=False):
        """
        Args:
            query_feat: (B, C, H, W)
            support_feat: (B, C, H, W)
            support_mask: (B, 1, H_orig, W_orig)
            return_corr: 是否返回correlation maps

        Returns:
            pred: (B, 2, H_orig, W_orig)
            corr_maps: list (if return_corr)
        """
        B, _, H, W = query_feat.shape

        # 输入投影
        q = self.input_proj(query_feat)
        s = self.input_proj(support_feat)

        # 调整mask尺寸
        mask = F.interpolate(support_mask, size=(H, W), mode='nearest')

        # 生成动态卷积核和原型
        dynamic_kernel, prototype = self.kernel_generator(s, mask)

        # 初始化prior mask (使用support mask)
        prior_mask = mask.clone()

        # 多阶段处理
        stage_outputs = []
        corr_maps = []

        for i in range(self.num_stages):
            # Slow path (全局语义)
            slow_out, attn = self.slow_paths[i](q, s, mask, prior_mask, prototype)

            # Fast path (局部细节)
            fast_out = self.fast_paths[i](q, s, mask, prior_mask, dynamic_kernel)

            # 融合
            fused = self.fusions[i](slow_out, fast_out)
            stage_outputs.append(fused)

            # 更新prior mask
            prior_mask = self.prior_predictors[i](fused)

            if return_corr:
                corr_maps.append(attn)

        # 聚合多阶段输出
        # 确保所有输出尺寸一致
        target_size = stage_outputs[0].shape[2:]
        aligned_outputs = []
        for out in stage_outputs:
            if out.shape[2:] != target_size:
                out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)
            aligned_outputs.append(out)

        concat = torch.cat(aligned_outputs, dim=1)

        # 解码
        pred = self.decoder(concat)

        # 上采样到原始分辨率 (patch_size=16)
        pred = F.interpolate(pred, size=(H * 16, W * 16), mode='bilinear', align_corners=False)

        if return_corr:
            return pred, corr_maps
        return pred


class SlowFastDecoderV3Lite(nn.Module):
    """
    SlowFast V3 Lite - 更轻量级版本

    参数量: ~10M
    适合: 小数据集、快速实验
    """

    def __init__(
        self,
        in_channels,
        hidden_dim=192,
        num_stages=2,
        num_heads=4,
        temperature=0.1,
        dropout=0.25
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages

        # 输入投影
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )

        # 动态卷积核生成
        self.kernel_generator = DynamicKernelGenerator(hidden_dim, hidden_dim,
                                                        kernel_size=3, num_kernels=3)

        # 多阶段 SlowFast
        self.slow_paths = nn.ModuleList()
        self.fast_paths = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.prior_predictors = nn.ModuleList()

        for i in range(num_stages):
            self.slow_paths.append(SlowPathV3(hidden_dim, num_heads, temperature, dropout))
            self.fast_paths.append(FastPathV3(hidden_dim, temperature, dropout))
            self.fusions.append(SlowFastFusionV3(hidden_dim, dropout))
            self.prior_predictors.append(PriorMaskPredictor(hidden_dim))

        # 解码头 (简化版)
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_dim * num_stages, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden_dim, 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, query_feat, support_feat, support_mask, return_corr=False):
        B, _, H, W = query_feat.shape

        # 输入投影
        q = self.input_proj(query_feat)
        s = self.input_proj(support_feat)

        # 调整mask尺寸
        mask = F.interpolate(support_mask, size=(H, W), mode='nearest')

        # 生成动态卷积核和原型
        dynamic_kernel, prototype = self.kernel_generator(s, mask)

        # 初始化prior mask
        prior_mask = mask.clone()

        # 多阶段处理
        stage_outputs = []
        corr_maps = []

        for i in range(self.num_stages):
            slow_out, attn = self.slow_paths[i](q, s, mask, prior_mask, prototype)
            fast_out = self.fast_paths[i](q, s, mask, prior_mask, dynamic_kernel)
            fused = self.fusions[i](slow_out, fast_out)
            stage_outputs.append(fused)
            prior_mask = self.prior_predictors[i](fused)

            if return_corr:
                corr_maps.append(attn)

        # 聚合输出
        target_size = stage_outputs[0].shape[2:]
        aligned_outputs = []
        for out in stage_outputs:
            if out.shape[2:] != target_size:
                out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)
            aligned_outputs.append(out)

        concat = torch.cat(aligned_outputs, dim=1)
        pred = self.decoder(concat)
        pred = F.interpolate(pred, size=(H * 16, W * 16), mode='bilinear', align_corners=False)

        if return_corr:
            return pred, corr_maps
        return pred
