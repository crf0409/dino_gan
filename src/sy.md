# Few-Shot Segmentation 实验记录

基于 DINOv3 Encoder 的小样本语义分割实验

---

## 1. 实验设置

### 1.1 Encoder 配置

| 编号 | Encoder 类型 | 参数量 | Embed Dim | Patch Size | 预训练方式 |
|------|-------------|--------|-----------|------------|-----------|
| E1 | DINOv3-ViT-S/14+ | 22M | 384 | 14 | 自监督 (LVD-142M) |

### 1.2 Decoder 配置

| 编号 | Decoder | 来源 | 参数量 | 核心机制 |
|------|---------|------|--------|----------|
| D1 | HDMNet | CVPR 2023 | 6.25M | 层级化解耦匹配 + 相关性蒸馏 |
| D2 | **DKMNet** | **Ours** | **15.77M** | 动态核生成 (DKG) + Mask-Aware Attention (MACA) + 双流解码 |

### 1.3 训练配置

| 参数 | 值 |
|------|-----|
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Weight Decay | 0.01 |
| LR Scheduler | poly (power=0.9) |
| Epochs | 50 |
| Batch Size | 4 |
| Seed | 42 |
| AMP | True |

---

## 2. 数据集: PASCAL-5^i

| 数据集 | 类别数 | 图像数 | Fold 划分 | 测试 episodes |
|--------|--------|--------|-----------|---------------|
| PASCAL-5^i | 20 | ~12,000 | 4-fold (5类/fold) | 1,000/fold |

### 类别划分

| Fold | 类别 |
|------|------|
| Fold-0 | aeroplane, bicycle, bird, boat, bottle |
| Fold-1 | bus, car, cat, chair, cow |
| Fold-2 | diningtable, dog, horse, motorbike, person |
| Fold-3 | pottedplant, sheep, sofa, train, tvmonitor |

---

## 3. 实验结果

### 3.1 主实验汇总 (1-shot mIoU %)

| 实验ID | Encoder | Decoder | Fold-0 | Fold-1 | Fold-2 | Fold-3 | Mean | 状态 |
|--------|---------|---------|--------|--------|--------|--------|------|------|
| EXP-003 | DINOv3-ViT-S/14+ | HDMNet | 62.90 | 58.67 | 48.30 | 57.17 | 56.76 | ✅ 完成 |
| **EXP-301** | **DINOv3-ViT-S/14+** | **DKMNet** | **63.11** | **63.89** | **51.52** | **63.96** | **60.62** | ✅ 完成 |

**提升幅度: DKMNet vs HDMNet**

| Fold-0 | Fold-1 | Fold-2 | Fold-3 | Mean |
|--------|--------|--------|--------|------|
| +0.21 | **+5.22** | +3.22 | **+6.79** | **+3.86** |

---

### 3.2 各 Fold 详细结果 (1-shot mIoU %)

#### EXP-003: DINOv3-ViT-S/14+ + HDMNet

| Fold | Fold-0 | Fold-1 | Fold-2 | Fold-3 | Mean |
|------|--------|--------|--------|--------|------|
| Run1 | 62.90 | 58.67 | 48.30 | 57.17 | 56.76 |

---

#### EXP-301: DINOv3-ViT-S/14+ + DKMNet ⭐

| Fold | Fold-0 | Fold-1 | Fold-2 | Fold-3 | Mean |
|------|--------|--------|--------|--------|------|
| Run1 | **63.11** | **63.89** | **51.52** | **63.96** | **60.62** |

---

### 3.3 效率指标

| Model | Encoder | Enc Params | Dec Params | Total Params | Inference (ms) | GPU Mem (GB) |
|-------|---------|------------|------------|--------------|----------------|--------------|
| EXP-003 (HDMNet) | DINOv3-ViT-S/14+ | 28.70M | 6.25M | 34.95M | 36.57 | 0.30 |
| **EXP-301 (DKMNet)** | **DINOv3-ViT-S/14+** | **28.70M** | **15.77M** | **44.47M** | **40.38** | **0.32** |

> 测试环境: RTX 3090, 448x448 输入, batch_size=1

---

## 4. 结果汇总

### 最终对比 (PASCAL-5^i, 1-shot mIoU %)

| Method | Encoder | Enc Params | Decoder | Dec Params | 1-shot | 备注 |
|--------|---------|------------|---------|------------|--------|------|
| HDMNet (论文) | ResNet-50 | 25M | HDMNet | - | 69.4 | 论文报告值 |
| Baseline (复现) | ResNet-50 | 25M | HDMNet | 6.25M | 54.50 | 我们复现 |
| Ours | DINOv3-ViT-S/14+ | 28.70M | HDMNet | 6.25M | 56.76 | ✅ 完成 |
| **Ours (Best)** | **DINOv3-ViT-S/14+** | **28.70M** | **DKMNet** | **15.77M** | **60.62** | ✅ **+3.86 vs HDMNet** |

---

## 5. Baseline 详细结果 (ResNet-50 + HDMNet)

**1-shot Results (mIoU %)**

| Fold | Fold-0 | Fold-1 | Fold-2 | Fold-3 | Mean |
|------|--------|--------|--------|--------|------|
| Run1 | 59.43 | 54.32 | 49.98 | 54.25 | 54.50 |

**5-shot Results (mIoU %)**

| Fold | Fold-0 | Fold-1 | Fold-2 | Fold-3 | Mean |
|------|--------|--------|--------|--------|------|
| Run1 | 57.82 | 60.59 | 50.52 | 51.27 | 55.05 |

---

## 6. 实验日志

| 日期 | 实验ID | 备注 |
|------|--------|------|
| 2026-01-02 | Baseline (ResNet50) | 全部 fold 完成 |
| 2026-01-03 | EXP-003 HDMNet | 全部 fold 完成, Mean=56.76% |
| 2026-01-04 | EXP-301 DKMNet fold0 | 完成, mIoU=63.11% |
| 2026-01-04 | EXP-301 DKMNet fold1 | 完成, mIoU=63.89% |
| 2026-01-04 | EXP-301 DKMNet fold2 | 完成, mIoU=51.52% |
| 2026-01-04 | EXP-301 DKMNet fold3 | 完成, mIoU=63.96% |
| 2026-01-05 | **DKMNet 全部完成** | **Mean=60.62%, 超越HDMNet +3.86%** |

---

## 7. DKMNet 核心创新

| 模块 | 名称 | 说明 |
|------|------|------|
| DKG | Dynamic Kernel Generator | 从support前景生成动态卷积核，直接用于query特征匹配 |
| MACA | Mask-Aware Cross Attention | Dual Softmax (Inverse + Standard)，显式融入mask信息 |
| Dual-Stream | Slow + Fast Path | Slow: 全局语义匹配; Fast: 局部细节匹配 + 动态卷积 |
| IPR | Iterative Prior Refinement | 多阶段prior mask迭代精化 |

