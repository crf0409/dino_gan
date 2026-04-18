# -*- coding: utf-8 -*-
"""
SCI风格可视化脚本

生成:
1. Encoder特征热力图
2. 模型推理效果对比图
3. Attention热力图
4. 训练曲线图

使用方法:
CUDA_VISIBLE_DEVICES=0 python visualize_sci.py
"""

import os
import sys
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches

# 设置SCI风格
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
    'axes.grid': False,
})

# 添加src路径
src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

dinov2_module = load_module('dinov2', os.path.join(src_path, 'models/encoders/dinov2.py'))
hdmnet_module = load_module('hdmnet', os.path.join(src_path, 'models/decoders/hdmnet.py'))
slowfast_v3_module = load_module('slowfast_v3', os.path.join(src_path, 'models/decoders/slowfast_v3.py'))

DINOv2Encoder = dinov2_module.DINOv2Encoder
HDMNetDecoder = hdmnet_module.HDMNetDecoder
SlowFastDecoderV3 = slowfast_v3_module.SlowFastDecoderV3

# VOC类别
VOC_CLASSES = ['bg', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
               'bus', 'car', 'cat', 'chair', 'cow', 'diningtable',
               'dog', 'horse', 'motorbike', 'person', 'pottedplant',
               'sheep', 'sofa', 'train', 'tvmonitor']

FOLD_CLASSES = {
    0: [1, 2, 3, 4, 5],
    1: [6, 7, 8, 9, 10],
    2: [11, 12, 13, 14, 15],
    3: [16, 17, 18, 19, 20],
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path, size=473):
    """加载图像"""
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size), Image.BILINEAR)
    img_np = np.array(img)

    # 归一化
    img_tensor = img_np / 255.0
    img_tensor = (img_tensor - IMAGENET_MEAN) / IMAGENET_STD
    img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).float().unsqueeze(0)

    return img_np, img_tensor


def load_mask(path, size=473, target_class=None):
    """加载mask"""
    mask = Image.open(path)
    mask = mask.resize((size, size), Image.NEAREST)
    mask_np = np.array(mask)

    if target_class is not None:
        binary_mask = (mask_np == target_class).astype(np.float32)
    else:
        binary_mask = (mask_np > 0).astype(np.float32)

    return mask_np, torch.from_numpy(binary_mask).unsqueeze(0).unsqueeze(0)


def get_sample_images(voc_root, fold=0, num_samples=3):
    """获取示例图像"""
    img_dir = os.path.join(voc_root, 'JPEGImages')
    mask_dir = os.path.join(voc_root, 'SegmentationClass')

    # 获取有分割标注的图像列表
    mask_files = [f.replace('.png', '') for f in os.listdir(mask_dir) if f.endswith('.png')]

    samples = []
    target_classes = FOLD_CLASSES[fold]

    random.seed(42)
    random.shuffle(mask_files)

    for img_id in mask_files:
        img_path = os.path.join(img_dir, f'{img_id}.jpg')
        mask_path = os.path.join(mask_dir, f'{img_id}.png')

        if not os.path.exists(img_path):
            continue

        # 检查是否包含目标类别
        mask = np.array(Image.open(mask_path))
        classes_in_mask = np.unique(mask)

        for cls in target_classes:
            if cls in classes_in_mask:
                samples.append({
                    'img_path': img_path,
                    'mask_path': mask_path,
                    'class_id': cls,
                    'class_name': VOC_CLASSES[cls]
                })
                break

        if len(samples) >= num_samples:
            break

    return samples


def load_checkpoint(checkpoint_path, encoder, decoder, device):
    """加载检查点"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        decoder.load_state_dict(checkpoint['model_state_dict'])
    elif 'decoder_state_dict' in checkpoint:
        decoder.load_state_dict(checkpoint['decoder_state_dict'])
    elif 'state_dict' in checkpoint:
        decoder.load_state_dict(checkpoint['state_dict'])
    else:
        decoder.load_state_dict(checkpoint)
    return decoder


def plot_encoder_heatmap(encoder, img_np, img_tensor, save_path, device='cuda'):
    """绘制Encoder特征热力图 (SCI风格)"""
    encoder.eval()
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        features = encoder(img_tensor)[0]

    feat = features[0].cpu().numpy()
    C, H, W = feat.shape

    # 创建图
    fig = plt.figure(figsize=(10, 3))
    gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.15)

    # (a) 原图
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(img_np)
    ax0.set_title('(a) Input', fontweight='bold')
    ax0.axis('off')

    # (b) 特征均值热力图
    ax1 = fig.add_subplot(gs[1])
    feat_mean = feat.mean(axis=0)
    feat_mean = (feat_mean - feat_mean.min()) / (feat_mean.max() - feat_mean.min() + 1e-8)
    im1 = ax1.imshow(feat_mean, cmap='viridis')
    ax1.set_title('(b) Feature Mean', fontweight='bold')
    ax1.axis('off')

    # (c) PCA可视化
    ax2 = fig.add_subplot(gs[2])
    feat_flat = feat.reshape(C, -1).T
    feat_centered = feat_flat - feat_flat.mean(axis=0)
    try:
        U, S, Vt = np.linalg.svd(feat_centered, full_matrices=False)
        pca_3 = U[:, :3] @ np.diag(S[:3])
        pca_3 = pca_3.reshape(H, W, 3)
        pca_3 = (pca_3 - pca_3.min()) / (pca_3.max() - pca_3.min() + 1e-8)
        ax2.imshow(pca_3)
    except:
        ax2.imshow(feat_mean, cmap='viridis')
    ax2.set_title('(c) PCA-RGB', fontweight='bold')
    ax2.axis('off')

    # (d) 叠加图
    ax3 = fig.add_subplot(gs[3])
    feat_resized = F.interpolate(
        torch.from_numpy(feat_mean).unsqueeze(0).unsqueeze(0).float(),
        size=img_np.shape[:2], mode='bilinear', align_corners=False
    ).squeeze().numpy()
    ax3.imshow(img_np)
    ax3.imshow(feat_resized, cmap='jet', alpha=0.5)
    ax3.set_title('(d) Overlay', fontweight='bold')
    ax3.axis('off')

    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"Saved: {save_path}")


def plot_comparison(encoder, hdmnet, dkmnet,
                   query_np, query_tensor, support_np, support_tensor, support_mask_tensor, gt_mask,
                   class_name, save_path, device='cuda'):
    """绘制模型对比图 (SCI风格)"""
    encoder.eval()
    hdmnet.eval()
    dkmnet.eval()

    query_tensor = query_tensor.to(device)
    support_tensor = support_tensor.to(device)
    support_mask_tensor = support_mask_tensor.to(device)

    with torch.no_grad():
        query_feat = encoder(query_tensor)[0]
        support_feat = encoder(support_tensor)[0]

        hdm_pred = hdmnet(query_feat, support_feat, support_mask_tensor)
        dkm_pred = dkmnet(query_feat, support_feat, support_mask_tensor)

    hdm_mask = torch.argmax(hdm_pred, dim=1)[0].cpu().numpy()
    dkm_mask = torch.argmax(dkm_pred, dim=1)[0].cpu().numpy()
    hdm_prob = F.softmax(hdm_pred, dim=1)[0, 1].cpu().numpy()
    dkm_prob = F.softmax(dkm_pred, dim=1)[0, 1].cpu().numpy()

    # 创建图
    fig = plt.figure(figsize=(12, 6))
    gs = GridSpec(2, 5, wspace=0.1, hspace=0.15)

    # 第一行: Query, Support, Support+Mask, GT, --
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(query_np)
    ax00.set_title(f'Query\n({class_name})', fontweight='bold', fontsize=10)
    ax00.axis('off')

    ax01 = fig.add_subplot(gs[0, 1])
    ax01.imshow(support_np)
    ax01.set_title('Support', fontweight='bold', fontsize=10)
    ax01.axis('off')

    ax02 = fig.add_subplot(gs[0, 2])
    ax02.imshow(support_np)
    support_mask_np = support_mask_tensor[0, 0].cpu().numpy()
    support_mask_resized = F.interpolate(
        support_mask_tensor, size=support_np.shape[:2], mode='nearest'
    )[0, 0].cpu().numpy()
    ax02.imshow(support_mask_resized, cmap='Reds', alpha=0.6)
    ax02.set_title('Support Mask', fontweight='bold', fontsize=10)
    ax02.axis('off')

    ax03 = fig.add_subplot(gs[0, 3])
    ax03.imshow(query_np)
    ax03.imshow(gt_mask, cmap='Greens', alpha=0.6)
    ax03.set_title('Ground Truth', fontweight='bold', fontsize=10)
    ax03.axis('off')

    # 空白或图例
    ax04 = fig.add_subplot(gs[0, 4])
    ax04.axis('off')
    # 添加图例
    legend_elements = [
        mpatches.Patch(facecolor='green', alpha=0.6, label='GT'),
        mpatches.Patch(facecolor='blue', alpha=0.6, label='HDMNet'),
        mpatches.Patch(facecolor='red', alpha=0.6, label='DKMNet'),
    ]
    ax04.legend(handles=legend_elements, loc='center', frameon=False, fontsize=10)

    # 第二行: HDMNet Pred, HDMNet Overlay, DKMNet Pred, DKMNet Overlay, Prob比较
    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(hdm_mask, cmap='Blues')
    ax10.set_title('HDMNet Pred', fontweight='bold', fontsize=10)
    ax10.axis('off')

    ax11 = fig.add_subplot(gs[1, 1])
    ax11.imshow(query_np)
    ax11.imshow(hdm_mask, cmap='Blues', alpha=0.5)
    ax11.set_title('HDMNet Overlay', fontweight='bold', fontsize=10)
    ax11.axis('off')

    ax12 = fig.add_subplot(gs[1, 2])
    ax12.imshow(dkm_mask, cmap='Reds')
    ax12.set_title('DKMNet Pred', fontweight='bold', fontsize=10)
    ax12.axis('off')

    ax13 = fig.add_subplot(gs[1, 3])
    ax13.imshow(query_np)
    ax13.imshow(dkm_mask, cmap='Reds', alpha=0.5)
    ax13.set_title('DKMNet Overlay', fontweight='bold', fontsize=10)
    ax13.axis('off')

    # 概率对比
    ax14 = fig.add_subplot(gs[1, 4])
    prob_diff = dkm_prob - hdm_prob
    im = ax14.imshow(prob_diff, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    ax14.set_title('Prob Diff\n(DKM-HDM)', fontweight='bold', fontsize=10)
    ax14.axis('off')
    cbar = plt.colorbar(im, ax=ax14, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"Saved: {save_path}")


def plot_training_curves(log_dirs, names, save_path):
    """绘制训练曲线对比图 (SCI风格)"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    colors = ['#2166ac', '#d73027', '#1a9850', '#7570b3']

    for idx, (log_dir, name) in enumerate(zip(log_dirs, names)):
        csv_path = os.path.join(log_dir, 'training_log.csv')
        if not os.path.exists(csv_path):
            continue

        # 读取CSV
        data = np.genfromtxt(csv_path, delimiter=',', skip_header=1)
        if len(data.shape) == 1:
            data = data.reshape(1, -1)

        epochs = data[:, 0]
        train_loss = data[:, 1]
        train_iou = data[:, 2]
        val_iou = data[:, 3]

        # 训练Loss
        axes[0].plot(epochs, train_loss, color=colors[idx], label=name, linewidth=1.5)

        # Val IoU
        axes[1].plot(epochs, val_iou * 100, color=colors[idx], label=name, linewidth=1.5)

    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Training Loss')
    axes[0].set_title('(a) Training Loss', fontweight='bold')
    axes[0].legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
    axes[0].grid(True, linestyle='--', alpha=0.3)

    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Validation mIoU (%)')
    axes[1].set_title('(b) Validation mIoU', fontweight='bold')
    axes[1].legend(loc='lower right', frameon=True, fancybox=False, edgecolor='black')
    axes[1].grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"Saved: {save_path}")


def plot_fold_comparison(results, save_path):
    """绘制各Fold结果对比柱状图 (SCI风格)"""
    folds = ['Fold-0', 'Fold-1', 'Fold-2', 'Fold-3']

    hdmnet_1shot = [62.90, 58.67, 48.30, 57.17]
    dkmnet_1shot = [63.11, 63.89, 51.52, 63.96]

    x = np.arange(len(folds))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    bars1 = ax.bar(x - width/2, hdmnet_1shot, width, label='HDMNet',
                   color='#2166ac', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, dkmnet_1shot, width, label='DKMNet (Ours)',
                   color='#d73027', edgecolor='black', linewidth=0.5)

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=9)

    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xlabel('Fold')
    ax.set_ylabel('mIoU (%)')
    ax.set_title('1-Shot Segmentation Performance Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')
    ax.set_ylim(40, 75)
    ax.grid(True, axis='y', linestyle='--', alpha=0.3)

    # 添加均值线
    hdm_mean = np.mean(hdmnet_1shot)
    dkm_mean = np.mean(dkmnet_1shot)
    ax.axhline(y=hdm_mean, color='#2166ac', linestyle='--', linewidth=1, alpha=0.7)
    ax.axhline(y=dkm_mean, color='#d73027', linestyle='--', linewidth=1, alpha=0.7)
    ax.text(3.6, hdm_mean + 0.5, f'Mean: {hdm_mean:.2f}', fontsize=9, color='#2166ac')
    ax.text(3.6, dkm_mean + 0.5, f'Mean: {dkm_mean:.2f}', fontsize=9, color='#d73027', fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close()
    print(f"Saved: {save_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--output_dir', type=str, default='visualizations_sci')
    parser.add_argument('--fold', type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    voc_root = 'dataset_seg/VOCdevkit/VOC2012'
    img_size = 473

    print("=" * 60)
    print("SCI Style Visualization")
    print("=" * 60)

    # 1. 绘制各Fold对比柱状图
    print("\n[1/5] Generating fold comparison bar chart...")
    plot_fold_comparison(None, os.path.join(args.output_dir, 'fold_comparison.png'))

    # 2. 绘制训练曲线
    print("\n[2/5] Generating training curves...")
    log_dirs = [
        f'logs_fss/EXP-003_dinov3_vits16plus_hdmnet_fold{args.fold}_1shot',
        f'logs_fss_v3/EXP-301_dinov3_vits16plus_slowfast_v3_fold{args.fold}_1shot',
    ]
    log_dirs = [d for d in log_dirs if os.path.exists(d)]
    if log_dirs:
        plot_training_curves(log_dirs, ['HDMNet', 'DKMNet'],
                            os.path.join(args.output_dir, 'training_curves.png'))

    # 3. 加载模型
    print("\n[3/5] Loading models...")
    encoder = DINOv2Encoder(model_name='dinov3_vits16plus', freeze=True).to(device)
    encoder.eval()
    in_channels = encoder.embed_dim

    hdmnet = HDMNetDecoder(in_channels=in_channels).to(device)
    dkmnet = SlowFastDecoderV3(in_channels=in_channels).to(device)

    # 加载checkpoint
    hdm_ckpt = f'logs_fss/EXP-003_dinov3_vits16plus_hdmnet_fold{args.fold}_1shot/best.pth'
    dkm_ckpt = f'logs_fss_v3/EXP-301_dinov3_vits16plus_slowfast_v3_fold{args.fold}_1shot/best.pth'

    if os.path.exists(hdm_ckpt):
        hdmnet = load_checkpoint(hdm_ckpt, encoder, hdmnet, device)
        print(f"  Loaded HDMNet from: {hdm_ckpt}")
    if os.path.exists(dkm_ckpt):
        dkmnet = load_checkpoint(dkm_ckpt, encoder, dkmnet, device)
        print(f"  Loaded DKMNet from: {dkm_ckpt}")

    hdmnet.eval()
    dkmnet.eval()

    # 4. 获取示例图像
    print("\n[4/5] Loading sample images...")
    samples = get_sample_images(voc_root, fold=args.fold, num_samples=3)

    if not samples:
        print("  No samples found, using test image")
        samples = [{'img_path': 'test_ye.jpeg', 'mask_path': None, 'class_id': 1, 'class_name': 'test'}]

    # 5. 生成可视化
    print("\n[5/5] Generating visualizations...")

    for i, sample in enumerate(samples[:3]):
        img_np, img_tensor = load_image(sample['img_path'], img_size)

        # Encoder热力图
        if i == 0:
            plot_encoder_heatmap(
                encoder, img_np, img_tensor,
                os.path.join(args.output_dir, 'encoder_heatmap.png'),
                device
            )

        # 模型对比图
        if sample['mask_path'] and os.path.exists(sample['mask_path']):
            gt_mask_full, support_mask = load_mask(sample['mask_path'], img_size, sample['class_id'])
            gt_mask = (gt_mask_full == sample['class_id']).astype(np.float32)

            plot_comparison(
                encoder, hdmnet, dkmnet,
                img_np, img_tensor, img_np, img_tensor, support_mask, gt_mask,
                sample['class_name'],
                os.path.join(args.output_dir, f'comparison_{i+1}_{sample["class_name"]}.png'),
                device
            )

    print("\n" + "=" * 60)
    print(f"All visualizations saved to: {args.output_dir}/")
    print("Files:")
    for f in sorted(os.listdir(args.output_dir)):
        print(f"  - {f}")
    print("=" * 60)


if __name__ == '__main__':
    main()
