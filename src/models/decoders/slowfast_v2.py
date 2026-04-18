# -*- coding: utf-8 -*-
"""
SlowFast V2 Decoder for Few-Shot Segmentation

设计目标: 全面超越 HDMNet

核心创新:
1. Bidirectional Correlation: Query↔Support 双向相关性 + Cycle Consistency
2. Progressive Prior Refinement: 渐进式Prior精化，Slow+Fast共同贡献
3. Prototype-Guided Matching: 类别原型增强匹配稳定性
4. Cross-Scale Aggregation: 跨尺度特征金字塔聚合
5. Slow-Fast Mutual Enhancement: Slow全局引导Fast细节，Fast细节精化Slow语义
6. Uncertainty-Aware Fusion: 不确定性感知的自适应融合
7. Dense Correlation Volume: 4D密集相关性体积

相比 SlowFast V1 的改进:
- 加入 Prior Mask 迭代精化机制
- 双向相关性确保匹配一致性
- 原型增强提升泛化能力
- 不确定性估计动态调整分支权重
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PrototypeExtractor(nn.Module):
    """
    前景原型提取器

    从support特征中提取masked前景原型
    """

    def __init__(self, in_channels, hidden_dim=256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, support_feat, support_mask):
        """
        Args:
            support_feat: (B, C, H, W)
            support_mask: (B, 1, H, W)
        Returns:
            prototype: (B, C) 前景原型
        """
        B, C, H, W = support_feat.shape

        # Flatten
        feat = support_feat.flatten(2)  # (B, C, HW)
        mask = support_mask.flatten(2)  # (B, 1, HW)

        # Masked average pooling
        mask_sum = mask.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, 1, 1)
        prototype = (feat * mask).sum(dim=-1) / mask_sum.squeeze(-1)  # (B, C)

        # Project
        prototype = self.proj(prototype)  # (B, hidden_dim)

        return prototype


class BidirectionalCorrelation(nn.Module):
    """
    双向相关性模块

    核心创新:
    1. Query→Support: 寻找query位置对应的support前景
    2. Support→Query: 寻找support前景对应的query位置
    3. Cycle Consistency: 双向一致性约束
    """

    def __init__(self, in_channels, hidden_dim=256, num_heads=8, temperature=0.07):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.temperature = temperature

        # Query 投影
        self.q_proj = nn.Linear(in_channels, hidden_dim)
        self.q_norm = nn.LayerNorm(in_channels)

        # Support 投影
        self.k_proj = nn.Linear(in_channels, hidden_dim)
        self.v_proj = nn.Linear(in_channels, hidden_dim)
        self.s_norm = nn.LayerNorm(in_channels)

        # 输出投影
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)  # 2x for bidirectional

        # 原型增强
        self.proto_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, query_feat, support_feat, support_mask, prototype=None):
        """
        Args:
            query_feat: (B, C, Hq, Wq)
            support_feat: (B, C, Hs, Ws)
            support_mask: (B, 1, Hs, Ws)
            prototype: (B, D) 可选的前景原型
        Returns:
            out: (B, D, Hq, Wq)
            corr_q2s: (B, HqWq, HsWs) Query→Support 相关性
            corr_s2q: (B, HsWs, HqWq) Support→Query 相关性
        """
        B, C, Hq, Wq = query_feat.shape
        _, _, Hs, Ws = support_feat.shape

        # Flatten
        q = query_feat.flatten(2).permute(0, 2, 1)  # (B, HqWq, C)
        s = support_feat.flatten(2).permute(0, 2, 1)  # (B, HsWs, C)
        mask = support_mask.flatten(2).permute(0, 2, 1)  # (B, HsWs, 1)

        # Normalize
        q = self.q_norm(q)
        s = self.s_norm(s)

        # Mask support
        s_masked = s * mask

        # Project
        Q = self.q_proj(q)  # (B, HqWq, D)
        K = self.k_proj(s_masked)  # (B, HsWs, D)
        V = self.v_proj(s_masked)  # (B, HsWs, D)

        # Normalize for cosine similarity
        Q_norm = F.normalize(Q, p=2, dim=-1)
        K_norm = F.normalize(K, p=2, dim=-1)

        # ===== Query → Support Correlation =====
        corr_q2s = torch.bmm(Q_norm, K_norm.transpose(1, 2))  # (B, HqWq, HsWs)
        corr_q2s = corr_q2s / self.temperature

        # Softmax along support axis (正向匹配)
        attn_q2s = F.softmax(corr_q2s, dim=-1)  # (B, HqWq, HsWs)

        # Apply attention
        out_q2s = torch.bmm(attn_q2s, V)  # (B, HqWq, D)

        # ===== Support → Query Correlation (Inverse) =====
        corr_s2q = corr_q2s.transpose(1, 2)  # (B, HsWs, HqWq)

        # Inverse Softmax: 沿 query 轴归一化 (HDMNet的关键设计)
        # 这确保对于每个support位置，哪些query位置最相关
        attn_s2q = F.softmax(corr_s2q, dim=-1)  # (B, HsWs, HqWq)

        # 反向传播匹配信息到query
        # V_q = Q (把Query当作Value)
        out_s2q = torch.bmm(attn_s2q.transpose(1, 2), V)  # (B, HqWq, D)

        # ===== Bidirectional Fusion =====
        out = torch.cat([out_q2s, out_s2q], dim=-1)  # (B, HqWq, 2D)

        # 原型门控增强
        if prototype is not None:
            proto_expanded = prototype.unsqueeze(1).expand(-1, Hq * Wq, -1)  # (B, HqWq, D)
            gate_input = torch.cat([out_q2s, proto_expanded], dim=-1)
            gate = self.proto_gate(gate_input)  # (B, HqWq, D)
            out_q2s = out_q2s * gate + proto_expanded * (1 - gate)
            out = torch.cat([out_q2s, out_s2q], dim=-1)

        out = self.out_proj(out)  # (B, HqWq, D)

        # Reshape
        out = out.permute(0, 2, 1).view(B, self.hidden_dim, Hq, Wq)

        return out, corr_q2s, corr_s2q


class SlowBranchV2(nn.Module):
    """
    Slow 分支 V2 - 全局语义匹配 + 原型增强

    改进:
    1. 加入 Self-Attention 增强全局上下文
    2. 使用原型引导匹配
    3. 多头注意力捕捉多种语义关系
    """

    def __init__(self, hidden_dim=256, num_heads=8, temperature=0.07, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.temperature = temperature

        # Self-Attention for feature enhancement
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )

        # Cross-Attention for matching
        self.cross_attn = BidirectionalCorrelation(hidden_dim, hidden_dim, num_heads, temperature)

        # Prior integration
        self.prior_fusion = nn.Sequential(
            nn.Conv2d(hidden_dim + 1, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

    def forward(self, query_feat, support_feat, support_mask, prior_mask=None, prototype=None):
        """
        Args:
            query_feat: (B, D, Hq, Wq)
            support_feat: (B, D, Hs, Ws)
            support_mask: (B, 1, Hs, Ws)
            prior_mask: (B, 1, Hq, Wq) 可选的先验掩码
            prototype: (B, D) 可选的前景原型
        Returns:
            out: (B, D, Hq, Wq)
            corr_q2s, corr_s2q: 相关性图
        """
        B, D, Hq, Wq = query_feat.shape

        # Self-Attention enhancement
        q_flat = query_feat.flatten(2).permute(0, 2, 1)  # (B, HqWq, D)
        q_norm = self.norm1(q_flat)
        q_attn, _ = self.self_attn(q_norm, q_norm, q_norm)
        q_flat = q_flat + q_attn
        q_flat = q_flat + self.ffn(self.norm2(q_flat))
        query_feat_enhanced = q_flat.permute(0, 2, 1).view(B, D, Hq, Wq)

        # Cross-Attention matching
        out, corr_q2s, corr_s2q = self.cross_attn(
            query_feat_enhanced, support_feat, support_mask, prototype
        )

        # Prior mask integration
        if prior_mask is not None:
            prior_resized = F.interpolate(prior_mask, size=(Hq, Wq), mode='bilinear', align_corners=False)
            out = self.prior_fusion(torch.cat([out, prior_resized], dim=1))

        return out, corr_q2s, corr_s2q


class FastBranchV2(nn.Module):
    """
    Fast 分支 V2 - 细节结构匹配 + 密集相关性

    改进:
    1. 4D 密集相关性体积
    2. 局部结构增强卷积
    3. 多尺度卷积核捕捉不同粒度细节
    """

    def __init__(self, hidden_dim=256, temperature=0.07):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature

        # 多尺度局部特征增强
        self.local_enhance = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, k, padding=k//2, groups=hidden_dim),
                nn.Conv2d(hidden_dim, hidden_dim, 1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()
            ) for k in [3, 5, 7]
        ])

        self.fuse_local = nn.Sequential(
            nn.Conv2d(hidden_dim * 3, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

        # 相关性投影
        self.q_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.k_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.v_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)

        # 输出投影
        self.out_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim)
        )

        # Prior integration
        self.prior_gate = nn.Sequential(
            nn.Conv2d(hidden_dim + 1, hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, query_feat, support_feat, support_mask, prior_mask=None):
        """
        Args:
            query_feat: (B, D, Hq, Wq)
            support_feat: (B, D, Hs, Ws)
            support_mask: (B, 1, Hs, Ws)
            prior_mask: (B, 1, Hq, Wq)
        Returns:
            out: (B, D, Hq, Wq)
            corr: (B, HqWq, HsWs)
        """
        B, D, Hq, Wq = query_feat.shape
        _, _, Hs, Ws = support_feat.shape

        # 多尺度局部增强
        q_locals = [enhance(query_feat) for enhance in self.local_enhance]
        s_locals = [enhance(support_feat) for enhance in self.local_enhance]

        q_enhanced = self.fuse_local(torch.cat(q_locals, dim=1))
        s_enhanced = self.fuse_local(torch.cat(s_locals, dim=1))

        # Mask support
        s_enhanced = s_enhanced * support_mask

        # 投影
        Q = self.q_proj(q_enhanced)  # (B, D, Hq, Wq)
        K = self.k_proj(s_enhanced)  # (B, D, Hs, Ws)
        V = self.v_proj(s_enhanced)  # (B, D, Hs, Ws)

        # Flatten for correlation
        Q_flat = Q.flatten(2)  # (B, D, HqWq)
        K_flat = K.flatten(2)  # (B, D, HsWs)
        V_flat = V.flatten(2)  # (B, D, HsWs)

        # Normalize for cosine similarity
        Q_norm = F.normalize(Q_flat, p=2, dim=1)
        K_norm = F.normalize(K_flat, p=2, dim=1)

        # 密集相关性
        corr = torch.bmm(Q_norm.transpose(1, 2), K_norm)  # (B, HqWq, HsWs)
        corr = corr / self.temperature

        # Dual softmax: 双向归一化增强匹配准确性
        attn_q = F.softmax(corr, dim=-1)  # 沿 support 轴
        attn_s = F.softmax(corr, dim=1)   # 沿 query 轴 (inverse)

        # 组合两个方向的注意力
        attn = (attn_q + attn_s) / 2

        # 匹配
        out = torch.bmm(V_flat, attn.transpose(1, 2))  # (B, D, HqWq)
        out = out.view(B, D, Hq, Wq)

        # Prior gate
        if prior_mask is not None:
            prior_resized = F.interpolate(prior_mask, size=(Hq, Wq), mode='bilinear', align_corners=False)
            gate = self.prior_gate(torch.cat([out, prior_resized], dim=1))
            out = out * gate

        out = self.out_proj(out) + query_feat  # 残差连接

        return out, corr


class UncertaintyEstimator(nn.Module):
    """
    不确定性估计模块

    预测每个位置的不确定性，用于动态调整Slow和Fast的权重
    """

    def __init__(self, hidden_dim=256):
        super().__init__()

        self.estimator = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 2, 1),  # 2 channels: slow_weight, fast_weight
            nn.Softmax(dim=1)
        )

    def forward(self, slow_feat, fast_feat):
        """
        Args:
            slow_feat: (B, D, H, W)
            fast_feat: (B, D, H, W)
        Returns:
            weights: (B, 2, H, W) - [slow_weight, fast_weight]
        """
        concat = torch.cat([slow_feat, fast_feat], dim=1)
        weights = self.estimator(concat)
        return weights


class SlowFastFusionV2(nn.Module):
    """
    SlowFast 融合模块 V2

    改进:
    1. 不确定性感知融合
    2. 双向信息交换
    3. 残差门控机制
    """

    def __init__(self, hidden_dim=256):
        super().__init__()

        # 不确定性估计
        self.uncertainty = UncertaintyEstimator(hidden_dim)

        # Slow → Fast: 全局语义引导
        self.slow_to_fast = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.Sigmoid()
        )

        # Fast → Slow: 细节补充
        self.fast_to_slow = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.Sigmoid()
        )

        # 最终融合
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

        # 残差投影
        self.residual_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)

    def forward(self, slow_feat, fast_feat):
        """
        Args:
            slow_feat: (B, D, H, W)
            fast_feat: (B, D, H, W)
        Returns:
            fused: (B, D, H, W)
        """
        # 不确定性权重
        weights = self.uncertainty(slow_feat, fast_feat)  # (B, 2, H, W)
        slow_weight = weights[:, 0:1]  # (B, 1, H, W)
        fast_weight = weights[:, 1:2]  # (B, 1, H, W)

        # 双向增强
        slow_enhanced = slow_feat * self.slow_to_fast(fast_feat)
        fast_enhanced = fast_feat * self.fast_to_slow(slow_feat)

        # 加权融合
        weighted_slow = slow_enhanced * slow_weight
        weighted_fast = fast_enhanced * fast_weight

        # 拼接融合
        concat = torch.cat([weighted_slow, weighted_fast], dim=1)
        fused = self.fusion(concat)

        # 残差
        residual = self.residual_proj((slow_feat + fast_feat) / 2)
        fused = fused + residual

        return fused


class PriorGenerator(nn.Module):
    """
    Prior Mask 生成器

    基于当前阶段的匹配结果生成下一阶段的prior
    """

    def __init__(self, hidden_dim=256):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, feat):
        """
        Args:
            feat: (B, D, H, W) 融合后的特征
        Returns:
            prior: (B, 1, H, W) Prior mask
        """
        return self.conv(feat)


class CrossScaleAggregator(nn.Module):
    """
    跨尺度特征聚合器 (FPN风格)
    """

    def __init__(self, hidden_dim=256, num_scales=3):
        super().__init__()
        self.num_scales = num_scales

        # Top-down pathway
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, 1) for _ in range(num_scales)
        ])

        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()
            ) for _ in range(num_scales)
        ])

    def forward(self, features):
        """
        Args:
            features: list of (B, D, H_i, W_i), from fine to coarse
        Returns:
            aggregated: list of (B, D, H_i, W_i)
        """
        # Lateral connections
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down pathway (from coarse to fine)
        for i in range(self.num_scales - 2, -1, -1):
            h, w = laterals[i].shape[2:]
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1], size=(h, w), mode='bilinear', align_corners=False
            )

        # FPN convolutions
        outputs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]

        return outputs


class SlowFastDecoderV2(nn.Module):
    """
    SlowFast Decoder V2 - 设计目标: 全面超越 HDMNet

    架构:
    ┌────────────────────────────────────────────────────────────────────┐
    │                      SlowFast V2 Decoder                           │
    ├────────────────────────────────────────────────────────────────────┤
    │                                                                    │
    │  Query/Support Features                                            │
    │         │                                                          │
    │    ┌────┴────┐                                                     │
    │    │Prototype│ ← 类别原型提取                                      │
    │    │Extractor│                                                     │
    │    └────┬────┘                                                     │
    │         │                                                          │
    │  ┌──────┴──────┐                                                   │
    │  │             │                                                   │
    │  ▼             ▼                                                   │
    │ ┌────┐      ┌────┐                                                 │
    │ │Slow│      │Fast│                                                 │
    │ │ V2 │ ←→   │ V2 │  ← 双向相关性 + Prior引导                       │
    │ └─┬──┘      └─┬──┘                                                 │
    │   │    ╳     │      ← 互信息交换                                   │
    │   └────┬─────┘                                                     │
    │        ▼                                                           │
    │  ┌───────────┐                                                     │
    │  │Uncertainty│  ← 不确定性感知融合                                 │
    │  │  Fusion   │                                                     │
    │  └─────┬─────┘                                                     │
    │        ▼                                                           │
    │  ┌───────────┐                                                     │
    │  │  Prior    │  ← 生成下一阶段的prior                              │
    │  │ Generator │                                                     │
    │  └─────┬─────┘                                                     │
    │        │                                                           │
    │        ▼  (重复 num_stages 次)                                     │
    │                                                                    │
    │  ┌───────────┐                                                     │
    │  │Cross-Scale│  ← FPN风格聚合                                      │
    │  │Aggregator │                                                     │
    │  └─────┬─────┘                                                     │
    │        ▼                                                           │
    │  ┌───────────┐                                                     │
    │  │  Decoder  │  ← 从粗到细解码                                     │
    │  │   Head    │                                                     │
    │  └─────┬─────┘                                                     │
    │        ▼                                                           │
    │   Prediction                                                       │
    └────────────────────────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        in_channels,
        hidden_dim=256,
        num_stages=3,
        num_heads=8,
        temperature=0.07,
        dropout=0.1
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages

        # 输入投影
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

        # 原型提取器
        self.prototype_extractor = PrototypeExtractor(hidden_dim, hidden_dim)

        # 多阶段 SlowFast V2 模块
        self.slow_branches = nn.ModuleList()
        self.fast_branches = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.prior_generators = nn.ModuleList()

        for i in range(num_stages):
            self.slow_branches.append(
                SlowBranchV2(hidden_dim, num_heads, temperature, dropout)
            )
            self.fast_branches.append(
                FastBranchV2(hidden_dim, temperature)
            )
            self.fusions.append(SlowFastFusionV2(hidden_dim))
            self.prior_generators.append(PriorGenerator(hidden_dim))

        # 下采样
        self.downsamples = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()
            ) for _ in range(num_stages - 1)
        ])

        # 跨尺度聚合
        self.cross_scale_agg = CrossScaleAggregator(hidden_dim, num_stages)

        # 解码器
        self.decoder_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()
            ) for _ in range(num_stages - 1)
        ])

        # 辅助分类头 (用于深度监督)
        self.aux_heads = nn.ModuleList([
            nn.Conv2d(hidden_dim, 2, 1) for _ in range(num_stages)
        ])

        # 主分类头
        self.cls_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 4, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 4, 2, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, query_feat, support_feat, support_mask, return_corr=False):
        """
        Args:
            query_feat: (B, C, Hq, Wq)
            support_feat: (B, C, Hs, Ws)
            support_mask: (B, 1, Hs, Ws)
            return_corr: 是否返回相关性图

        Returns:
            pred_mask: (B, 2, H, W)
            aux_preds: list of auxiliary predictions (for deep supervision)
            corr_maps: list (if return_corr)
        """
        B, _, Hq, Wq = query_feat.shape

        # 输入投影
        q = self.input_proj(query_feat)
        s = self.input_proj(support_feat)

        # 提取前景原型
        prototype = self.prototype_extractor(s, support_mask)

        # 构建多尺度特征
        q_feats = [q]
        s_feats = [s]
        masks = [support_mask]

        for i in range(self.num_stages - 1):
            q_feats.append(self.downsamples[i](q_feats[-1]))
            s_feats.append(self.downsamples[i](s_feats[-1]))
            masks.append(F.interpolate(masks[-1], size=s_feats[-1].shape[2:], mode='nearest'))

        # 初始化 prior mask (使用 support mask 的下采样版本)
        prior_mask = F.interpolate(support_mask, size=q_feats[0].shape[2:], mode='bilinear', align_corners=False)

        # 各阶段 SlowFast V2 匹配
        fused_feats = []
        aux_preds = []
        corr_maps = []

        for i in range(self.num_stages):
            # 当前尺度的 prior
            current_prior = F.interpolate(prior_mask, size=q_feats[i].shape[2:], mode='bilinear', align_corners=False)

            # Slow 分支 (全局语义匹配)
            slow_out, corr_q2s, corr_s2q = self.slow_branches[i](
                q_feats[i], s_feats[i], masks[i], current_prior, prototype
            )

            # Fast 分支 (局部细节匹配)
            fast_out, fast_corr = self.fast_branches[i](
                q_feats[i], s_feats[i], masks[i], current_prior
            )

            # 融合
            fused = self.fusions[i](slow_out, fast_out)
            fused_feats.append(fused)

            # 更新 prior mask
            prior_mask = self.prior_generators[i](fused)

            # 辅助预测 (深度监督)
            aux_pred = self.aux_heads[i](fused)
            aux_pred = F.interpolate(aux_pred, size=(Hq * 16, Wq * 16), mode='bilinear', align_corners=False)
            aux_preds.append(aux_pred)

            if return_corr:
                corr_maps.append({
                    'q2s': corr_q2s,
                    's2q': corr_s2q,
                    'fast': fast_corr
                })

        # 跨尺度聚合
        aggregated_feats = self.cross_scale_agg(fused_feats)

        # 解码器 (从粗到细)
        x = aggregated_feats[-1]

        for i in range(self.num_stages - 2, -1, -1):
            # 上采样
            x_up = F.interpolate(x, size=aggregated_feats[i].shape[2:], mode='bilinear', align_corners=False)
            # 融合
            x = self.decoder_blocks[self.num_stages - 2 - i](
                torch.cat([x_up, aggregated_feats[i]], dim=1)
            )

        # 主分类
        pred = self.cls_head(x)

        # 上采样到原始分辨率
        pred = F.interpolate(pred, size=(Hq * 16, Wq * 16), mode='bilinear', align_corners=False)

        if return_corr:
            return pred, aux_preds, corr_maps
        return pred, aux_preds

    def compute_loss(self, pred, aux_preds, target, aux_weight=0.4):
        """
        计算总损失 (主损失 + 深度监督辅助损失)

        Args:
            pred: (B, 2, H, W) 主预测
            aux_preds: list of (B, 2, H, W) 辅助预测
            target: (B, H, W) 真值
            aux_weight: 辅助损失权重

        Returns:
            loss: scalar
        """
        # 主损失
        main_loss = F.cross_entropy(pred, target)

        # 辅助损失 (深度监督)
        aux_loss = 0.0
        for aux_pred in aux_preds:
            aux_loss += F.cross_entropy(aux_pred, target)
        aux_loss /= len(aux_preds)

        # 总损失
        total_loss = main_loss + aux_weight * aux_loss

        return total_loss, {'main': main_loss.item(), 'aux': aux_loss.item()}

    def compute_distillation_loss(self, corr_maps, distill_temperature=1.0):
        """
        相关性蒸馏损失

        从粗粒度蒸馏到细粒度，同时加入双向一致性约束
        """
        if len(corr_maps) < 2:
            return torch.tensor(0.0, device=corr_maps[0]['q2s'].device)

        total_loss = 0.0

        for i in range(len(corr_maps) - 1):
            # 学生 (更细)
            student_q2s = corr_maps[i]['q2s']
            student_s2q = corr_maps[i]['s2q']

            # 教师 (更粗)
            teacher_q2s = corr_maps[i + 1]['q2s']
            teacher_s2q = corr_maps[i + 1]['s2q']

            # 粗到细蒸馏
            B = student_q2s.shape[0]
            H_s = int(math.sqrt(student_q2s.shape[1]))
            H_t = int(math.sqrt(teacher_q2s.shape[1]))

            # Q2S 蒸馏
            teacher_q2s_avg = teacher_q2s.mean(dim=-1).view(B, 1, H_t, H_t)
            teacher_q2s_up = F.interpolate(teacher_q2s_avg, size=(H_s, H_s), mode='bilinear', align_corners=False)
            teacher_q2s_up = teacher_q2s_up.view(B, -1)

            student_q2s_avg = student_q2s.mean(dim=-1)

            student_prob = F.log_softmax(student_q2s_avg / distill_temperature, dim=-1)
            teacher_prob = F.softmax(teacher_q2s_up / distill_temperature, dim=-1)

            kl_loss = F.kl_div(student_prob, teacher_prob, reduction='batchmean')
            total_loss += kl_loss

            # Cycle consistency: Q2S 和 S2Q 应该一致
            # corr_q2s @ corr_s2q ≈ Identity
            cycle = torch.bmm(
                F.softmax(student_q2s / distill_temperature, dim=-1),
                F.softmax(student_s2q / distill_temperature, dim=-1)
            )
            identity = torch.eye(cycle.shape[1], device=cycle.device).unsqueeze(0).expand(B, -1, -1)
            cycle_loss = F.mse_loss(cycle, identity)
            total_loss += 0.1 * cycle_loss

        return total_loss / (len(corr_maps) - 1)
