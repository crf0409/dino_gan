# -*- coding: utf-8 -*-
"""
Paper Visualization Script - Complete Figure Generation

Generates all figures needed for an academic paper on Few-Shot Segmentation.

Usage:
CUDA_VISIBLE_DEVICES=0 python visualize_paper.py --output_dir paper_figures
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from PIL import Image
import json
import glob
import random

# Set style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 150

# Add src path
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Colors for plots
COLORS = {
    'resnet_hdmnet': '#2E86AB',      # Blue
    'dinov3_hdmnet': '#A23B72',      # Purple
    'resnet_slowfast': '#F18F01',    # Orange
    'dinov3_slowfast_v1': '#C73E1D', # Red
    'dinov3_slowfast_v2': '#3A7D44', # Green
    'dinov3_dkmnet': '#E63946',      # Bright Red
    'resnet': '#1E88E5',             # Blue
    'vgg': '#43A047',                # Green
    'dinov3': '#E53935',             # Red
}

# ============================================================
# Data Extraction Functions
# ============================================================

def extract_all_results(logs_fss, logs_fss_v2, logs_fss_v3):
    """Extract all experiment results from log directories"""
    results = {}

    # Find all training_log.csv files
    for log_dir in [logs_fss, logs_fss_v2, logs_fss_v3]:
        if not os.path.exists(log_dir):
            continue
        for exp_dir in glob.glob(os.path.join(log_dir, 'EXP-*')):
            csv_path = os.path.join(exp_dir, 'training_log.csv')
            if os.path.exists(csv_path):
                exp_name = os.path.basename(exp_dir)
                # Read last line for best_iou
                with open(csv_path, 'r') as f:
                    lines = f.readlines()
                    if len(lines) > 1:
                        last_line = lines[-1].strip().split(',')
                        best_iou = float(last_line[5]) if len(last_line) > 5 else 0.0
                        results[exp_name] = {
                            'best_iou': best_iou,
                            'csv_path': csv_path
                        }
    return results


def parse_exp_name(exp_name):
    """Parse experiment name to extract components"""
    # Examples:
    # EXP-001_resnet50_hdmnet_fold0_1shot
    # EXP-003_dinov3_vits16plus_hdmnet_fold0_1shot
    # EXP-301_dinov3_vits16plus_slowfast_v3_fold0_1shot
    parts = exp_name.split('_')
    exp_id = parts[0]  # EXP-001

    # Extract fold and shot from end
    shot = int(parts[-1].replace('shot', ''))
    fold = int(parts[-2].replace('fold', ''))

    # Determine encoder and decoder based on pattern
    if 'resnet50' in exp_name:
        encoder = 'resnet50'
        # Find decoder after resnet50
        idx = parts.index('resnet50')
        decoder = '_'.join(parts[idx+1:-2])
    elif 'dinov3' in exp_name:
        encoder = 'dinov3'
        # Find decoder after vits16plus
        if 'vits16plus' in parts:
            idx = parts.index('vits16plus')
            decoder = '_'.join(parts[idx+1:-2])
        else:
            decoder = '_'.join(parts[2:-2])
    else:
        encoder = parts[1]
        decoder = '_'.join(parts[2:-2])

    return exp_id, encoder, decoder, fold, shot


# ============================================================
# Figure 1: Main Comparison Bar Chart
# ============================================================

def plot_main_comparison(results, save_path):
    """Plot main comparison of all methods"""
    # Organize data
    methods = {
        'ResNet50+HDMNet': {'1shot': [], '5shot': []},
        'DINOv3+HDMNet': {'1shot': [], '5shot': []},
        'ResNet50+SlowFast': {'1shot': [], '5shot': []},
        'DINOv3+SlowFast-v1': {'1shot': [], '5shot': []},
        'DINOv3+SlowFast-v2': {'1shot': [], '5shot': []},
        'DINOv3+DKMNet': {'1shot': [], '5shot': []},
    }

    for exp_name, data in results.items():
        _, encoder, decoder, fold, shot = parse_exp_name(exp_name)
        shot_key = f'{shot}shot'
        iou = data['best_iou'] * 100

        if encoder == 'resnet50' and decoder == 'hdmnet':
            methods['ResNet50+HDMNet'][shot_key].append(iou)
        elif encoder == 'dinov3' and decoder == 'hdmnet':
            methods['DINOv3+HDMNet'][shot_key].append(iou)
        elif encoder == 'resnet50' and 'slowfast' in decoder:
            methods['ResNet50+SlowFast'][shot_key].append(iou)
        elif encoder == 'dinov3' and decoder == 'slowfast':
            methods['DINOv3+SlowFast-v1'][shot_key].append(iou)
        elif encoder == 'dinov3' and decoder == 'slowfast_v2':
            methods['DINOv3+SlowFast-v2'][shot_key].append(iou)
        elif encoder == 'dinov3' and decoder == 'slowfast_v3':
            methods['DINOv3+DKMNet'][shot_key].append(iou)

    # Calculate means
    method_names = list(methods.keys())
    means_1shot = [np.mean(methods[m]['1shot']) if methods[m]['1shot'] else 0 for m in method_names]
    means_5shot = [np.mean(methods[m]['5shot']) if methods[m]['5shot'] else 0 for m in method_names]

    # Plot
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(method_names))
    width = 0.35

    bars1 = ax.bar(x - width/2, means_1shot, width, label='1-shot', color='#2E86AB', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, means_5shot, width, label='5-shot', color='#E63946', edgecolor='black', linewidth=0.5)

    ax.set_ylabel('Mean IoU (%)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Method', fontsize=12, fontweight='bold')
    ax.set_title('Performance Comparison on PASCAL-5$^i$ Dataset', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(method_names, rotation=15, ha='right', fontsize=10)
    ax.legend(fontsize=11, loc='upper left')
    ax.set_ylim(45, 70)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        if height > 0:
            ax.annotate(f'{height:.1f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            ax.annotate(f'{height:.1f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================
# Figure 2: Encoder Comparison (ResNet vs DINOv3)
# ============================================================

def plot_encoder_comparison(results, save_path):
    """Plot encoder comparison with same decoder"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # HDMNet decoder comparison
    resnet_hdmnet_1shot = []
    dinov3_hdmnet_1shot = []

    for exp_name, data in results.items():
        _, encoder, decoder, fold, shot = parse_exp_name(exp_name)
        if shot == 1 and decoder == 'hdmnet':
            if encoder == 'resnet50':
                resnet_hdmnet_1shot.append((fold, data['best_iou'] * 100))
            elif encoder == 'dinov3':
                dinov3_hdmnet_1shot.append((fold, data['best_iou'] * 100))

    resnet_hdmnet_1shot.sort()
    dinov3_hdmnet_1shot.sort()

    folds = [f'Fold-{i}' for i in range(4)]
    resnet_vals = [x[1] for x in resnet_hdmnet_1shot]
    dinov3_vals = [x[1] for x in dinov3_hdmnet_1shot]

    x = np.arange(4)
    width = 0.35

    ax = axes[0]
    ax.bar(x - width/2, resnet_vals, width, label='ResNet-50', color='#1E88E5', edgecolor='black', linewidth=0.5)
    ax.bar(x + width/2, dinov3_vals, width, label='DINOv3-S', color='#E53935', edgecolor='black', linewidth=0.5)
    ax.set_ylabel('mIoU (%)', fontsize=11, fontweight='bold')
    ax.set_title('(a) Encoder Comparison with HDMNet Decoder', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    ax.legend(fontsize=10)
    ax.set_ylim(40, 70)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Mean comparison
    ax = axes[1]
    means = [np.mean(resnet_vals), np.mean(dinov3_vals)]
    colors = ['#1E88E5', '#E53935']
    bars = ax.bar(['ResNet-50', 'DINOv3-S'], means, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Mean mIoU (%)', fontsize=11, fontweight='bold')
    ax.set_title('(b) Average Performance', fontsize=12, fontweight='bold')
    ax.set_ylim(40, 70)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}%',
                   xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Add improvement arrow
    improvement = means[1] - means[0]
    ax.annotate(f'+{improvement:.2f}%',
               xy=(1.0, means[1] + 2),
               fontsize=12, fontweight='bold', color='green',
               ha='center')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================
# Figure 3: Decoder Ablation (v1 -> v2 -> v3)
# ============================================================

def plot_decoder_ablation(results, save_path):
    """Plot decoder ablation study"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Collect data
    versions = {'HDMNet': [], 'SlowFast-v1': [], 'SlowFast-v2': [], 'DKMNet': []}

    for exp_name, data in results.items():
        _, encoder, decoder, fold, shot = parse_exp_name(exp_name)
        if shot == 1 and encoder == 'dinov3':
            iou = data['best_iou'] * 100
            if decoder == 'hdmnet':
                versions['HDMNet'].append((fold, iou))
            elif decoder == 'slowfast':
                versions['SlowFast-v1'].append((fold, iou))
            elif decoder == 'slowfast_v2':
                versions['SlowFast-v2'].append((fold, iou))
            elif decoder == 'slowfast_v3':
                versions['DKMNet'].append((fold, iou))

    # Per-fold comparison
    ax = axes[0]
    folds = [f'Fold-{i}' for i in range(4)]
    x = np.arange(4)
    width = 0.2

    colors = ['#2E86AB', '#F18F01', '#3A7D44', '#E63946']
    labels = ['HDMNet', 'SlowFast-v1', 'SlowFast-v2', 'DKMNet']

    for i, (name, color) in enumerate(zip(labels, colors)):
        if versions[name]:
            vals = sorted(versions[name])
            ious = [v[1] for v in vals]
            offset = (i - 1.5) * width
            ax.bar(x + offset, ious, width, label=name, color=color, edgecolor='black', linewidth=0.5)

    ax.set_ylabel('mIoU (%)', fontsize=11, fontweight='bold')
    ax.set_title('(a) Decoder Ablation Study (Per-Fold)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    ax.legend(fontsize=9, loc='upper right')
    ax.set_ylim(45, 70)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Mean progression
    ax = axes[1]
    means = []
    for name in labels:
        if versions[name]:
            means.append(np.mean([v[1] for v in versions[name]]))
        else:
            means.append(0)

    bars = ax.bar(labels, means, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Mean mIoU (%)', fontsize=11, fontweight='bold')
    ax.set_title('(b) Progressive Improvement', fontsize=12, fontweight='bold')
    ax.set_ylim(50, 65)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.annotate(f'{height:.2f}%',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Draw improvement arrows
    for i in range(len(means) - 1):
        if means[i] > 0 and means[i+1] > 0:
            improvement = means[i+1] - means[i]
            color = 'green' if improvement > 0 else 'red'
            ax.annotate('', xy=(i+1, means[i+1]-1), xytext=(i, means[i]-1),
                       arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================
# Figure 4: Training Curves Comparison
# ============================================================

def plot_training_curves_all(results, save_path):
    """Plot training curves for all methods"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    methods = {
        'ResNet50+HDMNet': ('EXP-001', '#2E86AB'),
        'DINOv3+HDMNet': ('EXP-003', '#A23B72'),
        'DINOv3+SlowFast-v1': ('EXP-102', '#F18F01'),
        'DINOv3+DKMNet': ('EXP-301', '#E63946'),
    }

    for fold in range(4):
        ax = axes[fold // 2, fold % 2]

        for method_name, (exp_prefix, color) in methods.items():
            for exp_name, data in results.items():
                if exp_name.startswith(exp_prefix) and f'fold{fold}_1shot' in exp_name:
                    csv_path = data['csv_path']
                    try:
                        epochs, val_ious = [], []
                        with open(csv_path, 'r') as f:
                            lines = f.readlines()[1:]  # Skip header
                            for line in lines:
                                parts = line.strip().split(',')
                                epochs.append(int(parts[0]))
                                val_ious.append(float(parts[3]) * 100)
                        ax.plot(epochs, val_ious, label=method_name, color=color, linewidth=2)
                    except:
                        pass

        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Validation mIoU (%)', fontsize=11)
        ax.set_title(f'Fold-{fold}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_xlim(0, 50)
        ax.set_ylim(30, 70)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.suptitle('Training Curves Comparison (1-shot)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================
# Figure 5: 1-shot vs 5-shot Comparison
# ============================================================

def plot_shot_comparison(results, save_path):
    """Plot 1-shot vs 5-shot comparison"""
    fig, ax = plt.subplots(figsize=(10, 6))

    methods = ['ResNet50+HDMNet', 'DINOv3+HDMNet', 'DINOv3+DKMNet']
    shot_1 = []
    shot_5 = []

    method_map = {
        'ResNet50+HDMNet': ('resnet50', 'hdmnet'),
        'DINOv3+HDMNet': ('dinov3', 'hdmnet'),
        'DINOv3+DKMNet': ('dinov3', 'slowfast_v3'),
    }

    for method in methods:
        enc, dec = method_map[method]
        vals_1, vals_5 = [], []
        for exp_name, data in results.items():
            _, encoder, decoder, fold, shot = parse_exp_name(exp_name)
            if encoder == enc and decoder == dec:
                if shot == 1:
                    vals_1.append(data['best_iou'] * 100)
                elif shot == 5:
                    vals_5.append(data['best_iou'] * 100)
        shot_1.append(np.mean(vals_1) if vals_1 else 0)
        shot_5.append(np.mean(vals_5) if vals_5 else 0)

    x = np.arange(len(methods))
    width = 0.35

    bars1 = ax.bar(x - width/2, shot_1, width, label='1-shot', color='#2E86AB', edgecolor='black')
    bars2 = ax.bar(x + width/2, shot_5, width, label='5-shot', color='#E63946', edgecolor='black')

    ax.set_ylabel('Mean mIoU (%)', fontsize=12, fontweight='bold')
    ax.set_title('1-shot vs 5-shot Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(50, 70)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.annotate(f'{height:.1f}',
                           xy=(bar.get_x() + bar.get_width()/2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================
# Figure 6: Radar Chart for Per-Fold Performance
# ============================================================

def plot_radar_chart(results, save_path):
    """Plot radar chart for per-fold performance"""
    from math import pi

    methods = {
        'ResNet50+HDMNet': ('resnet50', 'hdmnet', '#2E86AB'),
        'DINOv3+HDMNet': ('dinov3', 'hdmnet', '#A23B72'),
        'DINOv3+DKMNet': ('dinov3', 'slowfast_v3', '#E63946'),
    }

    categories = ['Fold-0', 'Fold-1', 'Fold-2', 'Fold-3']
    N = len(categories)

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    for method_name, (enc, dec, color) in methods.items():
        values = []
        for fold in range(4):
            for exp_name, data in results.items():
                _, encoder, decoder, f, shot = parse_exp_name(exp_name)
                if encoder == enc and decoder == dec and f == fold and shot == 1:
                    values.append(data['best_iou'] * 100)
                    break
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=method_name, color=color)
        ax.fill(angles, values, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12)
    ax.set_ylim(40, 70)
    ax.set_title('Per-Fold Performance Comparison (1-shot)', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================
# Figure 7-9: Encoder Feature Heatmaps
# ============================================================

class VGGEncoder(torch.nn.Module):
    """VGG-16 Encoder for feature extraction"""
    def __init__(self, pretrained=True):
        super().__init__()
        import torchvision.models as models
        vgg = models.vgg16(weights='IMAGENET1K_V1' if pretrained else None)
        # Use features up to pool4 (layer 23)
        self.features = vgg.features[:24]

    def forward(self, x):
        feat = self.features(x)
        return [feat]


def plot_encoder_heatmaps(image_path, save_path, device='cuda'):
    """Plot feature heatmaps for different encoders (ResNet, VGG, DINOv3)"""
    dinov2_module = load_module('dinov2', os.path.join(src_path, 'models/encoders/dinov2.py'))
    resnet_module = load_module('resnet', os.path.join(src_path, 'models/encoders/resnet.py'))

    DINOv2Encoder = dinov2_module.DINOv2Encoder
    ResNetEncoder = resnet_module.ResNetEncoder

    # Load image
    img = Image.open(image_path).convert('RGB')
    img = img.resize((448, 448), Image.BILINEAR)
    img_np = np.array(img)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_tensor = (img_np / 255.0 - mean) / std
    img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).float().unsqueeze(0).to(device)

    # Load encoders
    encoders = {
        'VGG-16': VGGEncoder(pretrained=True).to(device),
        'ResNet-50': ResNetEncoder(backbone='resnet50', pretrained=True).to(device),
        'DINOv3-S': DINOv2Encoder(model_name='dinov3_vits16plus', freeze=True).to(device),
    }

    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(2, 5, figure=fig, width_ratios=[1, 1, 1, 1, 1], height_ratios=[1, 1])

    # Original image
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(img_np)
    ax.set_title('Input Image', fontsize=12, fontweight='bold')
    ax.axis('off')

    ax = fig.add_subplot(gs[1, 0])
    ax.axis('off')

    col = 1
    feat_means = {}
    for enc_name, encoder in encoders.items():
        encoder.eval()
        with torch.no_grad():
            feat = encoder(img_tensor)[0][0].cpu().numpy()  # (C, H, W)

        C, H, W = feat.shape

        # Feature mean heatmap
        feat_mean = feat.mean(axis=0)
        feat_mean = (feat_mean - feat_mean.min()) / (feat_mean.max() - feat_mean.min() + 1e-8)
        feat_means[enc_name] = (feat_mean, H, W)

        ax = fig.add_subplot(gs[0, col])
        im = ax.imshow(feat_mean, cmap='jet')
        ax.set_title(f'{enc_name}\nMean Activation\n(C={C}, {H}x{W})', fontsize=10, fontweight='bold')
        ax.axis('off')

        # PCA visualization
        feat_flat = feat.reshape(C, -1).T
        feat_centered = feat_flat - feat_flat.mean(axis=0)
        U, S, Vt = np.linalg.svd(feat_centered, full_matrices=False)
        pca_3 = U[:, :3] @ np.diag(S[:3])
        pca_3 = pca_3.reshape(H, W, 3)
        pca_3 = (pca_3 - pca_3.min()) / (pca_3.max() - pca_3.min() + 1e-8)

        ax = fig.add_subplot(gs[1, col])
        ax.imshow(pca_3)
        ax.set_title(f'{enc_name}\nPCA RGB', fontsize=10, fontweight='bold')
        ax.axis('off')

        col += 1

    # Overlay comparison for DINOv3
    ax = fig.add_subplot(gs[0, 4])
    ax.imshow(img_np)
    feat_mean, H, W = feat_means['DINOv3-S']
    feat_resized = F.interpolate(
        torch.from_numpy(feat_mean).unsqueeze(0).unsqueeze(0).float(),
        size=img_np.shape[:2], mode='bilinear', align_corners=False
    ).squeeze().numpy()
    ax.imshow(feat_resized, cmap='jet', alpha=0.5)
    ax.set_title('DINOv3 Overlay', fontsize=10, fontweight='bold')
    ax.axis('off')

    ax = fig.add_subplot(gs[1, 4])
    # Summary text
    ax.text(0.5, 0.6, 'DINOv3 Features:', transform=ax.transAxes, ha='center', va='center',
            fontsize=11, fontweight='bold')
    ax.text(0.5, 0.4, '• More semantic', transform=ax.transAxes, ha='center', va='center', fontsize=10)
    ax.text(0.5, 0.25, '• Object-aware', transform=ax.transAxes, ha='center', va='center', fontsize=10)
    ax.text(0.5, 0.1, '• Higher resolution', transform=ax.transAxes, ha='center', va='center', fontsize=10)
    ax.axis('off')

    plt.suptitle('Encoder Feature Comparison: VGG-16 vs ResNet-50 vs DINOv3-S', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

    # Clean up
    del encoders
    torch.cuda.empty_cache()


# ============================================================
# Figure 10-15: Qualitative Comparisons
# ============================================================

def load_pascal_sample(data_dir, fold, class_idx=0):
    """Load a sample from PASCAL-5i dataset"""
    # Find image files
    img_dir = os.path.join(data_dir, 'VOCdevkit/VOC2012/JPEGImages')
    mask_dir = os.path.join(data_dir, 'VOCdevkit/VOC2012/SegmentationClass')

    if not os.path.exists(img_dir):
        # Try alternative paths
        img_dir = os.path.join(data_dir, 'JPEGImages')
        mask_dir = os.path.join(data_dir, 'SegmentationClass')

    if os.path.exists(img_dir):
        img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        if img_files:
            random.seed(42 + fold + class_idx)
            selected = random.choice(img_files[:100])
            img_path = os.path.join(img_dir, selected)
            mask_path = os.path.join(mask_dir, selected.replace('.jpg', '.png'))

            if os.path.exists(img_path):
                return img_path, mask_path if os.path.exists(mask_path) else None

    return None, None


def plot_qualitative_comparison(encoder, decoders, sample_data, save_path, device='cuda'):
    """Plot qualitative comparison of different decoders"""
    query_np, query_tensor, support_np, support_tensor, support_mask = sample_data

    query_tensor = query_tensor.to(device)
    support_tensor = support_tensor.to(device)
    support_mask = support_mask.to(device)

    encoder.eval()
    with torch.no_grad():
        query_feat = encoder(query_tensor)[0]
        support_feat = encoder(support_tensor)[0]

    predictions = {}
    for name, decoder in decoders.items():
        decoder.eval()
        with torch.no_grad():
            pred = decoder(query_feat, support_feat, support_mask)
            if isinstance(pred, tuple):
                pred = pred[0]
            pred_mask = torch.argmax(pred, dim=1)[0].cpu().numpy()
            pred_prob = F.softmax(pred, dim=1)[0, 1].cpu().numpy()
            predictions[name] = (pred_mask, pred_prob)

    # Plot
    n_decoders = len(decoders)
    fig, axes = plt.subplots(2, n_decoders + 2, figsize=(4 * (n_decoders + 2), 8))

    # Row 1: Query, Support, Decoder predictions
    axes[0, 0].imshow(query_np)
    axes[0, 0].set_title('Query Image', fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(support_np)
    support_mask_np = support_mask[0, 0].cpu().numpy()
    axes[0, 1].imshow(support_mask_np, cmap='Reds', alpha=0.5)
    axes[0, 1].set_title('Support + Mask', fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')

    col = 2
    for name, (pred_mask, pred_prob) in predictions.items():
        axes[0, col].imshow(query_np)
        axes[0, col].imshow(pred_mask, cmap='Greens', alpha=0.5)
        axes[0, col].set_title(f'{name}\nPrediction', fontsize=11, fontweight='bold')
        axes[0, col].axis('off')
        col += 1

    # Row 2: Probability maps
    axes[1, 0].axis('off')
    axes[1, 1].imshow(support_mask_np, cmap='gray')
    axes[1, 1].set_title('Support Mask', fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')

    col = 2
    for name, (pred_mask, pred_prob) in predictions.items():
        im = axes[1, col].imshow(pred_prob, cmap='jet', vmin=0, vmax=1)
        axes[1, col].set_title(f'{name}\nProbability', fontsize=11, fontweight='bold')
        axes[1, col].axis('off')
        col += 1

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def generate_qualitative_figures(data_dir, logs_fss, logs_fss_v3, output_dir, device='cuda', num_samples=5):
    """Generate multiple qualitative comparison figures"""
    dinov2_module = load_module('dinov2', os.path.join(src_path, 'models/encoders/dinov2.py'))
    hdmnet_module = load_module('hdmnet', os.path.join(src_path, 'models/decoders/hdmnet.py'))
    slowfast_v3_module = load_module('slowfast_v3', os.path.join(src_path, 'models/decoders/slowfast_v3.py'))

    DINOv2Encoder = dinov2_module.DINOv2Encoder
    HDMNetDecoder = hdmnet_module.HDMNetDecoder
    SlowFastDecoderV3 = slowfast_v3_module.SlowFastDecoderV3

    # Load encoder
    encoder = DINOv2Encoder(model_name='dinov3_vits16plus', freeze=True).to(device)
    in_channels = encoder.embed_dim

    # Load decoders with checkpoints
    hdmnet = HDMNetDecoder(in_channels=in_channels).to(device)
    dkmnet = SlowFastDecoderV3(in_channels=in_channels).to(device)

    # Load checkpoints
    hdmnet_ckpt = os.path.join(logs_fss, 'EXP-003_dinov3_vits16plus_hdmnet_fold0_1shot/best.pth')
    dkmnet_ckpt = os.path.join(logs_fss_v3, 'EXP-301_dinov3_vits16plus_slowfast_v3_fold0_1shot/best.pth')

    if os.path.exists(hdmnet_ckpt):
        ckpt = torch.load(hdmnet_ckpt, map_location=device, weights_only=False)
        if 'model_state_dict' in ckpt:
            hdmnet.load_state_dict(ckpt['model_state_dict'])
        else:
            hdmnet.load_state_dict(ckpt)

    if os.path.exists(dkmnet_ckpt):
        ckpt = torch.load(dkmnet_ckpt, map_location=device, weights_only=False)
        if 'model_state_dict' in ckpt:
            dkmnet.load_state_dict(ckpt['model_state_dict'])
        else:
            dkmnet.load_state_dict(ckpt)

    decoders = {'HDMNet': hdmnet, 'DKMNet': dkmnet}

    # Find sample images
    img_dir = os.path.join(data_dir, 'VOCdevkit/VOC2012/JPEGImages')
    mask_dir = os.path.join(data_dir, 'VOCdevkit/VOC2012/SegmentationClass')

    if os.path.exists(img_dir):
        img_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])[:100]
        random.seed(42)
        random.shuffle(img_files)

        sample_idx = 0
        for i, img_file in enumerate(img_files[:num_samples * 2]):
            img_path = os.path.join(img_dir, img_file)
            mask_path = os.path.join(mask_dir, img_file.replace('.jpg', '.png'))

            if not os.path.exists(mask_path):
                continue

            # Load and preprocess
            img = Image.open(img_path).convert('RGB').resize((448, 448), Image.BILINEAR)
            mask = Image.open(mask_path).resize((448, 448), Image.NEAREST)

            img_np = np.array(img)
            mask_np = np.array(mask)

            # Check if mask has foreground
            if mask_np.max() == 0 or mask_np.max() == 255:
                continue

            # Create binary mask for first class
            fg_classes = np.unique(mask_np)
            fg_classes = fg_classes[(fg_classes > 0) & (fg_classes < 255)]
            if len(fg_classes) == 0:
                continue

            binary_mask = (mask_np == fg_classes[0]).astype(np.float32)

            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_tensor = (img_np / 255.0 - mean) / std
            img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).float().unsqueeze(0)

            support_mask = torch.from_numpy(binary_mask).unsqueeze(0).unsqueeze(0).float()

            sample_data = (img_np, img_tensor, img_np.copy(), img_tensor.clone(), support_mask)

            save_path = os.path.join(output_dir, f'qualitative_{sample_idx + 1}.png')
            plot_qualitative_comparison(encoder, decoders, sample_data, save_path, device)

            sample_idx += 1
            if sample_idx >= num_samples:
                break

    # Clean up
    del encoder, hdmnet, dkmnet
    torch.cuda.empty_cache()


# ============================================================
# Figure 16: Architecture Diagram (Placeholder)
# ============================================================

def plot_architecture_placeholder(save_path):
    """Create a placeholder for architecture diagram"""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Draw boxes for components
    boxes = [
        {'xy': (0.05, 0.4), 'width': 0.15, 'height': 0.4, 'label': 'Query\nImage'},
        {'xy': (0.05, 0.1), 'width': 0.15, 'height': 0.25, 'label': 'Support\nImage+Mask'},
        {'xy': (0.25, 0.3), 'width': 0.15, 'height': 0.4, 'label': 'DINOv3\nEncoder'},
        {'xy': (0.45, 0.2), 'width': 0.25, 'height': 0.6, 'label': 'DKMNet\nDecoder'},
        {'xy': (0.75, 0.35), 'width': 0.15, 'height': 0.3, 'label': 'Output\nMask'},
    ]

    colors = ['#E3F2FD', '#E3F2FD', '#FFECB3', '#FFCDD2', '#C8E6C9']

    for box, color in zip(boxes, colors):
        rect = mpatches.FancyBboxPatch(
            box['xy'], box['width'], box['height'],
            boxstyle="round,pad=0.02",
            facecolor=color, edgecolor='black', linewidth=2
        )
        ax.add_patch(rect)
        ax.text(box['xy'][0] + box['width']/2, box['xy'][1] + box['height']/2,
               box['label'], ha='center', va='center', fontsize=10, fontweight='bold')

    # Draw arrows
    arrow_props = dict(arrowstyle='->', color='black', lw=2)
    ax.annotate('', xy=(0.25, 0.5), xytext=(0.2, 0.5), arrowprops=arrow_props)
    ax.annotate('', xy=(0.25, 0.22), xytext=(0.2, 0.22), arrowprops=arrow_props)
    ax.annotate('', xy=(0.45, 0.5), xytext=(0.4, 0.5), arrowprops=arrow_props)
    ax.annotate('', xy=(0.75, 0.5), xytext=(0.7, 0.5), arrowprops=arrow_props)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('DKMNet Architecture Overview', fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================
# Figure 17: Method Comparison Table as Figure
# ============================================================

def plot_comparison_table(results, save_path):
    """Create a comparison table as a figure"""
    methods = {
        'ResNet50+HDMNet': ('resnet50', 'hdmnet'),
        'DINOv3+HDMNet': ('dinov3', 'hdmnet'),
        'DINOv3+SlowFast-v1': ('dinov3', 'slowfast'),
        'DINOv3+SlowFast-v2': ('dinov3', 'slowfast_v2'),
        'DINOv3+DKMNet': ('dinov3', 'slowfast_v3'),
    }

    data = []
    for method_name, (enc, dec) in methods.items():
        fold_results_1 = [0, 0, 0, 0]
        fold_results_5 = [0, 0, 0, 0]
        for exp_name, exp_data in results.items():
            _, encoder, decoder, fold, shot = parse_exp_name(exp_name)
            if encoder == enc and decoder == dec:
                if shot == 1:
                    fold_results_1[fold] = exp_data['best_iou'] * 100
                elif shot == 5:
                    fold_results_5[fold] = exp_data['best_iou'] * 100

        mean_1 = np.mean([x for x in fold_results_1 if x > 0]) if any(fold_results_1) else 0
        mean_5 = np.mean([x for x in fold_results_5 if x > 0]) if any(fold_results_5) else 0
        data.append([method_name] + [f'{x:.1f}' if x > 0 else '-' for x in fold_results_1] + [f'{mean_1:.2f}'])

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.axis('off')

    columns = ['Method', 'Fold-0', 'Fold-1', 'Fold-2', 'Fold-3', 'Mean']
    table = ax.table(
        cellText=data,
        colLabels=columns,
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Style header
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Highlight best row
    for i in range(len(columns)):
        table[(len(data), i)].set_facecolor('#E2EFDA')

    plt.title('PASCAL-5$^i$ Results (1-shot mIoU %)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


# ============================================================
# Main Function
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Generate all paper figures')
    parser.add_argument('--output_dir', type=str, default='paper_figures', help='Output directory')
    parser.add_argument('--data_dir', type=str, default='dataset_seg', help='Dataset directory')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    logs_fss = 'logs_fss'
    logs_fss_v2 = 'logs_fss_v2'
    logs_fss_v3 = 'logs_fss_v3'

    print("="*60)
    print("Paper Figure Generation")
    print("="*60)

    # Extract all results
    print("\n[1/12] Extracting experiment results...")
    results = extract_all_results(logs_fss, logs_fss_v2, logs_fss_v3)
    print(f"  Found {len(results)} experiments")

    # Generate figures
    print("\n[2/12] Generating main comparison bar chart...")
    plot_main_comparison(results, os.path.join(args.output_dir, 'fig1_main_comparison.png'))

    print("\n[3/12] Generating encoder comparison...")
    plot_encoder_comparison(results, os.path.join(args.output_dir, 'fig2_encoder_comparison.png'))

    print("\n[4/12] Generating decoder ablation study...")
    plot_decoder_ablation(results, os.path.join(args.output_dir, 'fig3_decoder_ablation.png'))

    print("\n[5/12] Generating training curves...")
    plot_training_curves_all(results, os.path.join(args.output_dir, 'fig4_training_curves.png'))

    print("\n[6/12] Generating 1-shot vs 5-shot comparison...")
    plot_shot_comparison(results, os.path.join(args.output_dir, 'fig5_shot_comparison.png'))

    print("\n[7/12] Generating radar chart...")
    plot_radar_chart(results, os.path.join(args.output_dir, 'fig6_radar_chart.png'))

    print("\n[8/12] Generating encoder feature heatmaps...")
    # Find a sample image
    img_dir = os.path.join(args.data_dir, 'VOCdevkit/VOC2012/JPEGImages')
    if os.path.exists(img_dir):
        img_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
        if img_files:
            sample_img = os.path.join(img_dir, img_files[0])
            plot_encoder_heatmaps(sample_img, os.path.join(args.output_dir, 'fig7_encoder_heatmaps.png'), args.device)
    else:
        print("  Skipped: Dataset not found")

    print("\n[9/12] Generating qualitative comparisons...")
    generate_qualitative_figures(args.data_dir, logs_fss, logs_fss_v3, args.output_dir, args.device, num_samples=5)

    print("\n[10/12] Generating architecture diagram...")
    plot_architecture_placeholder(os.path.join(args.output_dir, 'fig_architecture.png'))

    print("\n[11/12] Generating comparison table figure...")
    plot_comparison_table(results, os.path.join(args.output_dir, 'fig_table.png'))

    print("\n[12/12] Generating additional encoder heatmaps for multiple images...")
    if os.path.exists(img_dir):
        img_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')][:5]
        for i, img_file in enumerate(img_files):
            sample_img = os.path.join(img_dir, img_file)
            plot_encoder_heatmaps(sample_img, os.path.join(args.output_dir, f'fig_encoder_heatmap_{i+1}.png'), args.device)

    # Summary
    print("\n" + "="*60)
    print("All figures generated!")
    print("="*60)
    print(f"\nOutput directory: {args.output_dir}/")
    print("\nGenerated files:")
    for f in sorted(os.listdir(args.output_dir)):
        if f.endswith('.png'):
            print(f"  - {f}")


if __name__ == '__main__':
    main()
