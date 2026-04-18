# -*- coding: utf-8 -*-
"""
Qualitative Visualization - Generate Inference Comparison Figures

Usage:
CUDA_VISIBLE_DEVICES=0 python visualize_qualitative.py --output_dir paper_figures
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
import random

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.0

src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_image(img_path, size=448):
    """Load and preprocess image"""
    img = Image.open(img_path).convert('RGB')
    img = img.resize((size, size), Image.BILINEAR)
    img_np = np.array(img)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_tensor = (img_np / 255.0 - mean) / std
    img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).float().unsqueeze(0)

    return img_np, img_tensor


def load_mask(mask_path, size=448):
    """Load and process mask"""
    mask = Image.open(mask_path)
    mask = mask.resize((size, size), Image.NEAREST)
    mask_np = np.array(mask)
    return mask_np


def compute_iou(pred, target):
    """Compute IoU between prediction and target"""
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return intersection / (union + 1e-8)


def generate_comparison_figure(encoder, decoders, query_data, support_data, gt_mask, save_path, device='cuda'):
    """Generate a comparison figure for multiple decoders"""
    query_np, query_tensor = query_data
    support_np, support_tensor, support_mask = support_data

    query_tensor = query_tensor.to(device)
    support_tensor = support_tensor.to(device)
    support_mask_tensor = torch.from_numpy(support_mask).unsqueeze(0).unsqueeze(0).float().to(device)

    # Get encoder features
    encoder.eval()
    with torch.no_grad():
        query_feat = encoder(query_tensor)[0]
        support_feat = encoder(support_tensor)[0]

    # Get predictions from each decoder
    predictions = {}
    for name, decoder in decoders.items():
        decoder.eval()
        with torch.no_grad():
            pred = decoder(query_feat, support_feat, support_mask_tensor)
            if isinstance(pred, tuple):
                pred = pred[0]
            pred_mask = torch.argmax(pred, dim=1)[0].cpu().numpy()
            pred_prob = F.softmax(pred, dim=1)[0, 1].cpu().numpy()

            # Resize to original size
            pred_mask_resized = F.interpolate(
                torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float(),
                size=query_np.shape[:2], mode='nearest'
            ).squeeze().numpy().astype(int)

            pred_prob_resized = F.interpolate(
                torch.from_numpy(pred_prob).unsqueeze(0).unsqueeze(0).float(),
                size=query_np.shape[:2], mode='bilinear', align_corners=False
            ).squeeze().numpy()

            iou = compute_iou(pred_mask_resized, gt_mask)
            predictions[name] = {
                'mask': pred_mask_resized,
                'prob': pred_prob_resized,
                'iou': iou
            }

    # Create figure
    n_decoders = len(decoders)
    fig = plt.figure(figsize=(4 * (n_decoders + 3), 8))
    gs = GridSpec(2, n_decoders + 3, figure=fig)

    # Row 1: Query, Support+Mask, GT, Decoder predictions
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(query_np)
    ax.set_title('Query Image', fontsize=11, fontweight='bold')
    ax.axis('off')

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(support_np)
    ax.imshow(support_mask, cmap='Reds', alpha=0.5)
    ax.set_title('Support + Mask', fontsize=11, fontweight='bold')
    ax.axis('off')

    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(query_np)
    ax.imshow(gt_mask, cmap='Greens', alpha=0.5)
    ax.set_title('Ground Truth', fontsize=11, fontweight='bold')
    ax.axis('off')

    col = 3
    for name, pred_data in predictions.items():
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(query_np)
        ax.imshow(pred_data['mask'], cmap='Blues', alpha=0.5)
        ax.set_title(f'{name}\nIoU: {pred_data["iou"]*100:.1f}%', fontsize=11, fontweight='bold')
        ax.axis('off')
        col += 1

    # Row 2: Masks and probability maps
    ax = fig.add_subplot(gs[1, 0])
    ax.axis('off')

    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(support_mask, cmap='gray')
    ax.set_title('Support Mask', fontsize=10)
    ax.axis('off')

    ax = fig.add_subplot(gs[1, 2])
    ax.imshow(gt_mask, cmap='gray')
    ax.set_title('GT Mask', fontsize=10)
    ax.axis('off')

    col = 3
    for name, pred_data in predictions.items():
        ax = fig.add_subplot(gs[1, col])
        im = ax.imshow(pred_data['prob'], cmap='jet', vmin=0, vmax=1)
        ax.set_title(f'{name} Prob', fontsize=10)
        ax.axis('off')
        col += 1

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate qualitative comparison figures')
    parser.add_argument('--output_dir', type=str, default='paper_figures', help='Output directory')
    parser.add_argument('--data_dir', type=str, default='dataset_seg', help='Dataset directory')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load modules
    dinov2_module = load_module('dinov2', os.path.join(src_path, 'models/encoders/dinov2.py'))
    hdmnet_module = load_module('hdmnet', os.path.join(src_path, 'models/decoders/hdmnet.py'))
    slowfast_v3_module = load_module('slowfast_v3', os.path.join(src_path, 'models/decoders/slowfast_v3.py'))

    DINOv2Encoder = dinov2_module.DINOv2Encoder
    HDMNetDecoder = hdmnet_module.HDMNetDecoder
    SlowFastDecoderV3 = slowfast_v3_module.SlowFastDecoderV3

    device = args.device

    print("Loading models...")

    # Load encoder
    encoder = DINOv2Encoder(model_name='dinov3_vits16plus', freeze=True).to(device)
    in_channels = encoder.embed_dim

    # Load decoders with checkpoints
    hdmnet = HDMNetDecoder(in_channels=in_channels).to(device)
    dkmnet = SlowFastDecoderV3(in_channels=in_channels).to(device)

    # Load checkpoints
    for fold in range(4):
        hdmnet_ckpt = f'logs_fss/EXP-003_dinov3_vits16plus_hdmnet_fold{fold}_1shot/best.pth'
        dkmnet_ckpt = f'logs_fss_v3/EXP-301_dinov3_vits16plus_slowfast_v3_fold{fold}_1shot/best.pth'

        if os.path.exists(hdmnet_ckpt):
            ckpt = torch.load(hdmnet_ckpt, map_location=device, weights_only=False)
            if 'model_state_dict' in ckpt:
                hdmnet.load_state_dict(ckpt['model_state_dict'])
            break

    for fold in range(4):
        dkmnet_ckpt = f'logs_fss_v3/EXP-301_dinov3_vits16plus_slowfast_v3_fold{fold}_1shot/best.pth'
        if os.path.exists(dkmnet_ckpt):
            ckpt = torch.load(dkmnet_ckpt, map_location=device, weights_only=False)
            if 'model_state_dict' in ckpt:
                dkmnet.load_state_dict(ckpt['model_state_dict'])
            break

    decoders = {'HDMNet': hdmnet, 'DKMNet': dkmnet}

    # Find sample images with valid masks
    img_dir = os.path.join(args.data_dir, 'VOCdevkit/VOC2012/JPEGImages')
    mask_dir = os.path.join(args.data_dir, 'VOCdevkit/VOC2012/SegmentationClass')

    # PASCAL-5i class names
    class_names = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                   'bus', 'car', 'cat', 'chair', 'cow',
                   'diningtable', 'dog', 'horse', 'motorbike', 'person',
                   'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']

    # Find valid pairs
    mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
    random.seed(42)
    random.shuffle(mask_files)

    sample_count = 0
    used_classes = set()

    print(f"\nGenerating {args.num_samples} qualitative comparison figures...")

    for mask_file in mask_files:
        if sample_count >= args.num_samples:
            break

        img_file = mask_file.replace('.png', '.jpg')
        img_path = os.path.join(img_dir, img_file)
        mask_path = os.path.join(mask_dir, mask_file)

        if not os.path.exists(img_path):
            continue

        # Load mask and find valid classes
        mask_np = load_mask(mask_path)
        unique_classes = np.unique(mask_np)
        valid_classes = [c for c in unique_classes if 0 < c < 255]

        if not valid_classes:
            continue

        # Pick a class that hasn't been used much
        for cls in valid_classes:
            if cls not in used_classes or len(used_classes) >= 20:
                target_class = cls
                used_classes.add(cls)
                break
        else:
            target_class = valid_classes[0]

        # Create binary mask for this class
        gt_mask = (mask_np == target_class).astype(np.float32)

        # Check mask size (skip very small or very large masks)
        mask_ratio = gt_mask.sum() / (gt_mask.shape[0] * gt_mask.shape[1])
        if mask_ratio < 0.01 or mask_ratio > 0.8:
            continue

        # Load query image
        query_np, query_tensor = load_image(img_path)

        # Use same image as support (episodic setup)
        support_np, support_tensor = query_np.copy(), query_tensor.clone()
        support_mask = gt_mask.copy()

        # Get class name
        class_name = class_names[target_class - 1] if target_class <= 20 else f'class_{target_class}'

        # Generate comparison figure
        save_path = os.path.join(args.output_dir, f'qualitative_{sample_count + 1}_{class_name}.png')
        generate_comparison_figure(
            encoder, decoders,
            (query_np, query_tensor),
            (support_np, support_tensor, support_mask),
            gt_mask,
            save_path,
            device
        )

        sample_count += 1

    # Generate a combined figure with multiple samples
    print("\nGenerating combined comparison figure...")

    # Collect data for combined figure
    combined_data = []
    for mask_file in mask_files[:20]:
        img_file = mask_file.replace('.png', '.jpg')
        img_path = os.path.join(img_dir, img_file)
        mask_path = os.path.join(mask_dir, mask_file)

        if not os.path.exists(img_path):
            continue

        mask_np = load_mask(mask_path)
        valid_classes = [c for c in np.unique(mask_np) if 0 < c < 255]
        if not valid_classes:
            continue

        target_class = valid_classes[0]
        gt_mask = (mask_np == target_class).astype(np.float32)
        mask_ratio = gt_mask.sum() / (gt_mask.shape[0] * gt_mask.shape[1])
        if mask_ratio < 0.02 or mask_ratio > 0.7:
            continue

        query_np, query_tensor = load_image(img_path)
        combined_data.append({
            'query_np': query_np,
            'query_tensor': query_tensor,
            'gt_mask': gt_mask,
            'class_name': class_names[target_class - 1] if target_class <= 20 else f'class_{target_class}'
        })

        if len(combined_data) >= 6:
            break

    # Create combined figure (3x6 grid: Query | GT | HDMNet | DKMNet for each sample)
    if combined_data:
        n_samples = len(combined_data)
        fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))

        for i, data in enumerate(combined_data):
            query_np = data['query_np']
            query_tensor = data['query_tensor'].to(device)
            gt_mask = data['gt_mask']
            support_mask_tensor = torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0).float().to(device)

            encoder.eval()
            with torch.no_grad():
                query_feat = encoder(query_tensor)[0]
                support_feat = query_feat.clone()

            # Query
            axes[i, 0].imshow(query_np)
            axes[i, 0].set_title(f'{data["class_name"]}' if i == 0 else '', fontsize=10)
            axes[i, 0].set_ylabel(f'Sample {i+1}', fontsize=10, rotation=0, labelpad=40)
            axes[i, 0].axis('off')

            # GT
            axes[i, 1].imshow(query_np)
            axes[i, 1].imshow(gt_mask, cmap='Greens', alpha=0.5)
            axes[i, 1].set_title('Ground Truth' if i == 0 else '', fontsize=10)
            axes[i, 1].axis('off')

            # HDMNet prediction
            hdmnet.eval()
            with torch.no_grad():
                pred = hdmnet(query_feat, support_feat, support_mask_tensor)
                if isinstance(pred, tuple):
                    pred = pred[0]
                pred_mask = torch.argmax(pred, dim=1)[0].cpu().numpy()
                pred_resized = F.interpolate(
                    torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float(),
                    size=query_np.shape[:2], mode='nearest'
                ).squeeze().numpy().astype(int)
                iou_hdm = compute_iou(pred_resized, gt_mask)

            axes[i, 2].imshow(query_np)
            axes[i, 2].imshow(pred_resized, cmap='Blues', alpha=0.5)
            axes[i, 2].set_title(f'HDMNet ({iou_hdm*100:.1f}%)' if i == 0 else f'{iou_hdm*100:.1f}%', fontsize=10)
            axes[i, 2].axis('off')

            # DKMNet prediction
            dkmnet.eval()
            with torch.no_grad():
                pred = dkmnet(query_feat, support_feat, support_mask_tensor)
                if isinstance(pred, tuple):
                    pred = pred[0]
                pred_mask = torch.argmax(pred, dim=1)[0].cpu().numpy()
                pred_resized = F.interpolate(
                    torch.from_numpy(pred_mask).unsqueeze(0).unsqueeze(0).float(),
                    size=query_np.shape[:2], mode='nearest'
                ).squeeze().numpy().astype(int)
                iou_dkm = compute_iou(pred_resized, gt_mask)

            axes[i, 3].imshow(query_np)
            axes[i, 3].imshow(pred_resized, cmap='Reds', alpha=0.5)
            axes[i, 3].set_title(f'DKMNet ({iou_dkm*100:.1f}%)' if i == 0 else f'{iou_dkm*100:.1f}%', fontsize=10)
            axes[i, 3].axis('off')

        plt.suptitle('Qualitative Comparison: HDMNet vs DKMNet', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, 'fig_qualitative_combined.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {args.output_dir}/fig_qualitative_combined.png")

    # Clean up
    del encoder, hdmnet, dkmnet
    torch.cuda.empty_cache()

    print(f"\nDone! Generated {sample_count} qualitative comparison figures.")


if __name__ == '__main__':
    main()
