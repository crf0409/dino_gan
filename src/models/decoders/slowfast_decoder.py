# -*- coding: utf-8 -*-
"""
SlowFast Decoder for Few-Shot Segmentation

核心创新:
1. Slow 分支: 全局语义匹配 (低分辨率, 大感受野, Cross-Attention)
2. Fast 分支: 结构细节匹配 (高分辨率, 小感受野, 密集匹配)
3. 双向融合: Slow→Fast 语义引导 + Fast→Slow 细节补充

相比 HDMNet 的优势:
- 双分支解耦全局与局部
- 双向信息流动
- 更好的细节保留
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class GlobalContextBlock(nn.Module):
    """全局上下文模块 - 用于 Slow 分支"""

    def __init__(self, in_channels, reduction=4):
        super().__init__()
        mid_channels = in_channels // reduction

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, mid_channels),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.shape
        y = self.pool(x).view(B, C)
        y = self.fc(y).view(B, C, 1, 1)
        return x * y


class LocalStructureBlock(nn.Module):
    """局部结构模块 - 用于 Fast 分支"""

    def __init__(self, in_channels, kernel_size=3):
        super().__init__()

        self.dwconv = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size, padding=kernel_size // 2,
            groups=in_channels
        )
        self.pwconv = nn.Conv2d(in_channels, in_channels, 1)
        self.norm = nn.BatchNorm2d(in_channels)
        self.act = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.pwconv(x)
        x = self.norm(x)
        x = self.act(x)
        return x + residual


class SlowBranchCorrelation(nn.Module):
    """
    Slow 分支相关性模块

    特点:
    - 全局 Cross-Attention
    - 低分辨率操作
    - 捕捉全局语义对应
    """

    def __init__(self, in_channels, hidden_dim=256, num_heads=8, temperature=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.temperature = temperature

        # Query/Key/Value 投影
        self.q_proj = nn.Linear(in_channels, hidden_dim)
        self.k_proj = nn.Linear(in_channels, hidden_dim)
        self.v_proj = nn.Linear(in_channels, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # 全局上下文增强
        self.global_context = GlobalContextBlock(hidden_dim)

        # LayerNorm
        self.norm_q = nn.LayerNorm(in_channels)
        self.norm_s = nn.LayerNorm(in_channels)

    def forward(self, query_feat, support_feat, support_mask):
        """
        Args:
            query_feat: (B, C, Hq, Wq)
            support_feat: (B, C, Hs, Ws)
            support_mask: (B, 1, Hs, Ws)
        Returns:
            out: (B, hidden_dim, Hq, Wq)
            attn: (B, num_heads, HqWq, HsWs)
        """
        B, C, Hq, Wq = query_feat.shape
        _, _, Hs, Ws = support_feat.shape

        # Flatten
        q = query_feat.flatten(2).permute(0, 2, 1)  # (B, HqWq, C)
        s = support_feat.flatten(2).permute(0, 2, 1)  # (B, HsWs, C)
        mask = support_mask.flatten(2).permute(0, 2, 1)  # (B, HsWs, 1)

        # Normalize
        q = self.norm_q(q)
        s = self.norm_s(s)

        # Mask support
        s = s * mask

        # Project
        Q = self.q_proj(q).view(B, Hq*Wq, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(s).view(B, Hs*Ws, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(s).view(B, Hs*Ws, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention
        attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn / self.temperature
        attn = F.softmax(attn, dim=-1)

        # Apply attention
        out = torch.matmul(attn, V)  # (B, num_heads, HqWq, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, Hq*Wq, self.hidden_dim)
        out = self.out_proj(out)

        # Reshape
        out = out.permute(0, 2, 1).view(B, self.hidden_dim, Hq, Wq)

        # Global context enhancement
        out = self.global_context(out)

        return out, attn


class FastBranchCorrelation(nn.Module):
    """
    Fast 分支相关性模块

    特点:
    - 密集局部匹配
    - 高分辨率操作
    - 保留结构细节
    """

    def __init__(self, in_channels, hidden_dim=256, kernel_size=3, temperature=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature

        # 局部特征增强
        self.local_enhance_q = LocalStructureBlock(in_channels, kernel_size)
        self.local_enhance_s = LocalStructureBlock(in_channels, kernel_size)

        # 投影
        self.q_proj = nn.Conv2d(in_channels, hidden_dim, 1)
        self.k_proj = nn.Conv2d(in_channels, hidden_dim, 1)
        self.v_proj = nn.Conv2d(in_channels, hidden_dim, 1)
        self.out_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)

        # 细节保留卷积
        self.detail_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim)
        )

    def forward(self, query_feat, support_feat, support_mask):
        """
        Args:
            query_feat: (B, C, Hq, Wq)
            support_feat: (B, C, Hs, Ws)
            support_mask: (B, 1, Hs, Ws)
        Returns:
            out: (B, hidden_dim, Hq, Wq)
            corr: (B, HqWq, HsWs)
        """
        B, C, Hq, Wq = query_feat.shape
        _, _, Hs, Ws = support_feat.shape

        # 局部增强
        q = self.local_enhance_q(query_feat)
        s = self.local_enhance_s(support_feat)

        # Mask support
        s = s * support_mask

        # 投影
        Q = self.q_proj(q)  # (B, D, Hq, Wq)
        K = self.k_proj(s)  # (B, D, Hs, Ws)
        V = self.v_proj(s)  # (B, D, Hs, Ws)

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
        corr = F.softmax(corr, dim=-1)

        # 匹配
        out = torch.bmm(V_flat, corr.transpose(1, 2))  # (B, D, HqWq)
        out = out.view(B, self.hidden_dim, Hq, Wq)
        out = self.out_proj(out)

        # 细节增强
        out = out + self.detail_conv(out)

        return out, corr


class SlowFastFusion(nn.Module):
    """
    双向融合模块

    Slow → Fast: 语义引导
    Fast → Slow: 细节补充
    """

    def __init__(self, hidden_dim=256):
        super().__init__()

        # Slow → Fast 语义引导
        self.slow_to_fast = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.Sigmoid()
        )

        # Fast → Slow 细节补充
        self.fast_to_slow = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.Sigmoid()
        )

        # 自适应融合权重
        self.fusion_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, 1),
            nn.Softmax(dim=1)
        )

        # 最终融合
        self.final_fusion = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )

    def forward(self, slow_feat, fast_feat):
        """
        Args:
            slow_feat: (B, D, H, W) from Slow branch
            fast_feat: (B, D, H, W) from Fast branch
        Returns:
            fused: (B, D, H, W)
        """
        # 双向交互
        slow_guided = slow_feat * self.slow_to_fast(fast_feat)
        fast_guided = fast_feat * self.fast_to_slow(slow_feat)

        # 自适应权重
        concat = torch.cat([slow_guided, fast_guided], dim=1)
        weights = self.fusion_weight(concat)  # (B, 2, 1, 1)

        # 加权融合
        fused = weights[:, 0:1] * slow_guided + weights[:, 1:2] * fast_guided

        # 最终融合
        fused = self.final_fusion(torch.cat([fused, slow_feat + fast_feat], dim=1))

        return fused


class SlowFastDecoder(nn.Module):
    """
    SlowFast Decoder for Few-Shot Segmentation

    架构:
    ┌─────────────────────────────────────────────────────────────┐
    │                     SlowFast Decoder                        │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │   Query/Support Features                                    │
    │           │                                                 │
    │     ┌─────┴─────┐                                          │
    │     ▼           ▼                                          │
    │  ┌──────┐   ┌──────┐                                       │
    │  │ Slow │   │ Fast │                                       │
    │  │Branch│   │Branch│                                       │
    │  │      │   │      │                                       │
    │  │Global│   │Local │                                       │
    │  │ Attn │   │ Corr │                                       │
    │  └──┬───┘   └──┬───┘                                       │
    │     │    ╳     │     ← 双向交互                            │
    │     └────┬─────┘                                           │
    │          ▼                                                  │
    │   ┌────────────┐                                           │
    │   │  SlowFast  │                                           │
    │   │   Fusion   │                                           │
    │   └─────┬──────┘                                           │
    │         ▼                                                   │
    │   ┌────────────┐                                           │
    │   │  Decoder   │                                           │
    │   │   Head     │                                           │
    │   └─────┬──────┘                                           │
    │         ▼                                                   │
    │    Prediction                                               │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        in_channels,
        hidden_dim=256,
        num_stages=3,
        num_heads=8,
        temperature=0.1
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages

        # 输入投影
        self.input_proj = nn.Conv2d(in_channels, hidden_dim, 1)

        # 多阶段 SlowFast 模块
        self.slow_branches = nn.ModuleList()
        self.fast_branches = nn.ModuleList()
        self.fusions = nn.ModuleList()

        for i in range(num_stages):
            self.slow_branches.append(
                SlowBranchCorrelation(hidden_dim, hidden_dim, num_heads, temperature)
            )
            self.fast_branches.append(
                FastBranchCorrelation(hidden_dim, hidden_dim, 3, temperature)
            )
            self.fusions.append(SlowFastFusion(hidden_dim))

        # 下采样 (用于多尺度)
        self.downsamples = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()
            ) for _ in range(num_stages - 1)
        ])

        # 解码器 (从粗到细)
        self.decoder_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()
            ) for _ in range(num_stages - 1)
        ])

        # 分类头
        self.cls_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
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
            corr_maps: list (if return_corr)
        """
        B, _, Hq, Wq = query_feat.shape

        # 输入投影
        q = self.input_proj(query_feat)
        s = self.input_proj(support_feat)

        # 多尺度特征
        q_feats = [q]
        s_feats = [s]
        masks = [support_mask]

        for i in range(self.num_stages - 1):
            q_feats.append(self.downsamples[i](q_feats[-1]))
            s_feats.append(self.downsamples[i](s_feats[-1]))
            masks.append(F.interpolate(masks[-1], size=s_feats[-1].shape[2:], mode='nearest'))

        # 各阶段 SlowFast 匹配
        fused_feats = []
        corr_maps = []

        for i in range(self.num_stages):
            # Slow 分支 (全局)
            slow_out, slow_attn = self.slow_branches[i](q_feats[i], s_feats[i], masks[i])

            # Fast 分支 (局部)
            fast_out, fast_corr = self.fast_branches[i](q_feats[i], s_feats[i], masks[i])

            # 融合
            fused = self.fusions[i](slow_out, fast_out)
            fused_feats.append(fused)

            if return_corr:
                corr_maps.append(fast_corr)

        # 解码器 (从粗到细)
        x = fused_feats[-1]

        for i in range(self.num_stages - 2, -1, -1):
            # 上采样
            x_up = F.interpolate(x, size=fused_feats[i].shape[2:], mode='bilinear', align_corners=False)
            # 融合
            x = self.decoder_blocks[self.num_stages - 2 - i](
                torch.cat([x_up, fused_feats[i]], dim=1)
            )

        # 分类
        pred = self.cls_head(x)

        # 上采样到原始分辨率
        pred = F.interpolate(pred, size=(Hq * 16, Wq * 16), mode='bilinear', align_corners=False)

        if return_corr:
            return pred, corr_maps
        return pred

    def compute_distillation_loss(self, corr_maps):
        """相关性蒸馏损失 (可选)"""
        if len(corr_maps) < 2:
            return torch.tensor(0.0, device=corr_maps[0].device)

        total_loss = 0.0
        for i in range(len(corr_maps) - 1):
            student = corr_maps[i]
            teacher = corr_maps[i + 1]

            # 上采样 teacher
            B, N_s, M_s = student.shape
            B, N_t, M_t = teacher.shape

            H_s = int(math.sqrt(N_s))
            H_t = int(math.sqrt(N_t))

            teacher_avg = teacher.mean(dim=-1).view(B, 1, H_t, H_t)
            teacher_up = F.interpolate(teacher_avg, size=(H_s, H_s), mode='bilinear', align_corners=False)
            teacher_up = teacher_up.view(B, -1)

            student_avg = student.mean(dim=-1)

            # KL Loss
            student_prob = F.log_softmax(student_avg, dim=-1)
            teacher_prob = F.softmax(teacher_up, dim=-1)
            total_loss += F.kl_div(student_prob, teacher_prob, reduction='batchmean')

        return total_loss / (len(corr_maps) - 1)
