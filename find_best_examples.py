# -*- coding: utf-8 -*-
"""
Find Best Examples - 找出DKMNet显著优于HDMNet的样本

Usage:
CUDA_VISIBLE_DEVICES=0 python find_best_examples.py --output_dir paper_figures
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
import random

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10

src_path = os.path.join(os.path.dirname(__file__), 'src')
sys.path.insert(0, src_path)

import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_image(img_path, size=448):
    img = Image.open(img_path).convert('RGB')
    img = img.resize((size, size), Image.BILINEAR)
    img_np = np.array(img)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_tensor = (img_np / 255.0 - mean) / std
    img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).float().unsqueeze(0)
    return img_np, img_tensor


def load_mask(mask_path, size=448):
    mask = Image.open(mask_path)
    mask = mask.resize((size, size), Image.NEAREST)
    return np.array(mask)


def compute_iou(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return intersection / (union + 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='paper_figures')
    parser.add_argument('--data_dir', type=str, default='dataset_seg')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--num_samples', type=int, default=200, help='Number of samples to evaluate')
    parser.add_argument('--top_k', type=int, default=10, help='Top K best examples to save')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    # Load modules
    dinov2_module = load_module('dinov2', os.path.join(src_path, 'models/encoders/dinov2.py'))
    hdmnet_module = load_module('hdmnet', os.path.join(src_path, 'models/decoders/hdmnet.py'))
    slowfast_v3_module = load_module('slowfast_v3', os.path.join(src_path, 'models/decoders/slowfast_v3.py'))

    DINOv2Encoder = dinov2_module.DINOv2Encoder
    HDMNetDecoder = hdmnet_module.HDMNetDecoder
    SlowFastDecoderV3 = slowfast_v3_module.SlowFastDecoderV3

    print("Loading models...")
    encoder = DINOv2Encoder(model_name='dinov3_vits16plus', freeze=True).to(device)
    in_channels = encoder.embed_dim

    hdmnet = HDMNetDecoder(in_channels=in_channels).to(device)
    dkmnet = SlowFastDecoderV3(in_channels=in_channels).to(device)

    # Load checkpoints
    hdmnet_ckpt = 'logs_fss/EXP-003_dinov3_vits16plus_hdmnet_fold0_1shot/best.pth'
    dkmnet_ckpt = 'logs_fss_v3/EXP-301_dinov3_vits16plus_slowfast_v3_fold0_1shot/best.pth'

    if os.path.exists(hdmnet_ckpt):
        ckpt = torch.load(hdmnet_ckpt, map_location=device, weights_only=False)
        if 'model_state_dict' in ckpt:
            hdmnet.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded HDMNet from {hdmnet_ckpt}")

    if os.path.exists(dkmnet_ckpt):
        ckpt = torch.load(dkmnet_ckpt, map_location=device, weights_only=False)
        if 'model_state_dict' in ckpt:
            dkmnet.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded DKMNet from {dkmnet_ckpt}")

    encoder.eval()
    hdmnet.eval()
    dkmnet.eval()

    # Dataset paths
    img_dir = os.path.join(args.data_dir, 'VOCdevkit/VOC2012/JPEGImages')
    mask_dir = os.path.join(args.data_dir, 'VOCdevkit/VOC2012/SegmentationClass')

    class_names = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                   'bus', 'car', 'cat', 'chair', 'cow',
                   'diningtable', 'dog', 'horse', 'motorbike', 'person',
                   'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']

    mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
    random.seed(42)
    random.shuffle(mask_files)

    print(f"\nEvaluating {args.num_samples} samples to find best examples...")
    print("=" * 70)

    results = []

    for idx, mask_file in enumerate(mask_files[:args.num_samples]):
        img_file = mask_file.replace('.png', '.jpg')
        img_path = os.path.join(img_dir, img_file)
        mask_path = os.path.join(mask_dir, mask_file)

        if not os.path.exists(img_path):
            continue

        mask_np = load_mask(mask_path)
        valid_classes = [c for c in np.unique(mask_np) if 0 < c < 255]

        if not valid_classes:
            continue

        for target_class in valid_classes:
            gt_mask = (mask_np == target_class).astype(np.float32)
            mask_ratio = gt_mask.sum() / (gt_mask.shape[0] * gt_mask.shape[1])

            if mask_ratio < 0.02 or mask_ratio > 0.7:
                continue

            query_np, query_tensor = load_image(img_path)
            query_tensor = query_tensor.to(device)
            support_mask_tensor = torch.from_numpy(gt_mask).unsqueeze(0).unsqueeze(0).float().to(device)

            with torch.no_grad():
                query_feat = encoder(query_tensor)[0]
                support_feat = query_feat.clone()

                # HDMNet prediction
                pred_hdm = hdmnet(query_feat, support_feat, support_mask_tensor)
                if isinstance(pred_hdm, tuple):
                    pred_hdm = pred_hdm[0]
                pred_hdm_mask = torch.argmax(pred_hdm, dim=1)[0].cpu().numpy()
                pred_hdm_resized = F.interpolate(
                    torch.from_numpy(pred_hdm_mask).unsqueeze(0).unsqueeze(0).float(),
                    size=query_np.shape[:2], mode='nearest'
                ).squeeze().numpy().astype(int)
                iou_hdm = compute_iou(pred_hdm_resized, gt_mask)

                # DKMNet prediction
                pred_dkm = dkmnet(query_feat, support_feat, support_mask_tensor)
                if isinstance(pred_dkm, tuple):
                    pred_dkm = pred_dkm[0]
                pred_dkm_mask = torch.argmax(pred_dkm, dim=1)[0].cpu().numpy()
                pred_dkm_resized = F.interpolate(
                    torch.from_numpy(pred_dkm_mask).unsqueeze(0).unsqueeze(0).float(),
                    size=query_np.shape[:2], mode='nearest'
                ).squeeze().numpy().astype(int)
                iou_dkm = compute_iou(pred_dkm_resized, gt_mask)

            improvement = iou_dkm - iou_hdm
            class_name = class_names[target_class - 1] if target_class <= 20 else f'class_{target_class}'

            results.append({
                'img_file': img_file,
                'mask_file': mask_file,
                'class': class_name,
                'class_id': target_class,
                'iou_hdm': iou_hdm,
                'iou_dkm': iou_dkm,
                'improvement': improvement,
                'query_np': query_np,
                'gt_mask': gt_mask,
                'pred_hdm': pred_hdm_resized,
                'pred_dkm': pred_dkm_resized,
                'pred_hdm_prob': F.softmax(pred_hdm, dim=1)[0, 1].cpu().numpy(),
                'pred_dkm_prob': F.softmax(pred_dkm, dim=1)[0, 1].cpu().numpy(),
            })

            if (idx + 1) % 20 == 0:
                print(f"Processed {idx + 1}/{args.num_samples} images...")

    print(f"\nTotal valid samples: {len(results)}")

    # Sort by improvement (DKMNet - HDMNet)
    results.sort(key=lambda x: x['improvement'], reverse=True)

    # Print top results
    print("\n" + "=" * 70)
    print("Top examples where DKMNet >> HDMNet:")
    print("=" * 70)
    print(f"{'Rank':<6} {'Image':<20} {'Class':<12} {'HDMNet':<10} {'DKMNet':<10} {'Improve':<10}")
    print("-" * 70)

    for i, r in enumerate(results[:20]):
        print(f"{i+1:<6} {r['img_file']:<20} {r['class']:<12} {r['iou_hdm']*100:>6.1f}%   {r['iou_dkm']*100:>6.1f}%   +{r['improvement']*100:>5.1f}%")

    # Generate figures for top K
    print(f"\n\nGenerating figures for top {args.top_k} examples...")

    for i, r in enumerate(results[:args.top_k]):
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))

        # Row 1: Images
        axes[0, 0].imshow(r['query_np'])
        axes[0, 0].set_title('Query Image', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(r['query_np'])
        axes[0, 1].imshow(r['gt_mask'], cmap='Greens', alpha=0.5)
        axes[0, 1].set_title(f'Ground Truth\n({r["class"]})', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(r['query_np'])
        axes[0, 2].imshow(r['pred_hdm'], cmap='Blues', alpha=0.5)
        axes[0, 2].set_title(f'HDMNet\nIoU: {r["iou_hdm"]*100:.1f}%', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')

        axes[0, 3].imshow(r['query_np'])
        axes[0, 3].imshow(r['pred_dkm'], cmap='Reds', alpha=0.5)
        axes[0, 3].set_title(f'DKMNet (Ours)\nIoU: {r["iou_dkm"]*100:.1f}%', fontsize=12, fontweight='bold', color='darkred')
        axes[0, 3].axis('off')

        # Row 2: Masks and probabilities
        axes[1, 0].imshow(r['gt_mask'], cmap='gray')
        axes[1, 0].set_title('GT Mask', fontsize=11)
        axes[1, 0].axis('off')

        # Resize probability maps
        prob_hdm = F.interpolate(
            torch.from_numpy(r['pred_hdm_prob']).unsqueeze(0).unsqueeze(0).float(),
            size=r['query_np'].shape[:2], mode='bilinear', align_corners=False
        ).squeeze().numpy()
        prob_dkm = F.interpolate(
            torch.from_numpy(r['pred_dkm_prob']).unsqueeze(0).unsqueeze(0).float(),
            size=r['query_np'].shape[:2], mode='bilinear', align_corners=False
        ).squeeze().numpy()

        axes[1, 1].imshow(r['pred_hdm'], cmap='gray')
        axes[1, 1].set_title('HDMNet Mask', fontsize=11)
        axes[1, 1].axis('off')

        im = axes[1, 2].imshow(prob_hdm, cmap='jet', vmin=0, vmax=1)
        axes[1, 2].set_title('HDMNet Prob', fontsize=11)
        axes[1, 2].axis('off')

        im = axes[1, 3].imshow(prob_dkm, cmap='jet', vmin=0, vmax=1)
        axes[1, 3].set_title('DKMNet Prob', fontsize=11)
        axes[1, 3].axis('off')

        improvement_pct = r['improvement'] * 100
        plt.suptitle(f'Example {i+1}: DKMNet improves +{improvement_pct:.1f}% over HDMNet',
                    fontsize=14, fontweight='bold', color='darkgreen')

        plt.tight_layout()
        save_path = os.path.join(args.output_dir, f'best_example_{i+1}_{r["class"]}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

    # Generate combined figure
    print("\nGenerating combined best examples figure...")
    n_show = min(6, args.top_k)
    fig, axes = plt.subplots(n_show, 4, figsize=(16, 4 * n_show))

    for i, r in enumerate(results[:n_show]):
        axes[i, 0].imshow(r['query_np'])
        axes[i, 0].set_ylabel(f'{r["class"]}\n+{r["improvement"]*100:.1f}%', fontsize=10, rotation=0, labelpad=50, color='darkgreen', fontweight='bold')
        if i == 0:
            axes[i, 0].set_title('Query', fontsize=11, fontweight='bold')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(r['query_np'])
        axes[i, 1].imshow(r['gt_mask'], cmap='Greens', alpha=0.5)
        if i == 0:
            axes[i, 1].set_title('Ground Truth', fontsize=11, fontweight='bold')
        axes[i, 1].axis('off')

        axes[i, 2].imshow(r['query_np'])
        axes[i, 2].imshow(r['pred_hdm'], cmap='Blues', alpha=0.5)
        if i == 0:
            axes[i, 2].set_title('HDMNet', fontsize=11, fontweight='bold')
        else:
            axes[i, 2].set_title(f'{r["iou_hdm"]*100:.1f}%', fontsize=10)
        axes[i, 2].axis('off')

        axes[i, 3].imshow(r['query_np'])
        axes[i, 3].imshow(r['pred_dkm'], cmap='Reds', alpha=0.5)
        if i == 0:
            axes[i, 3].set_title('DKMNet (Ours)', fontsize=11, fontweight='bold', color='darkred')
        else:
            axes[i, 3].set_title(f'{r["iou_dkm"]*100:.1f}%', fontsize=10, color='darkred', fontweight='bold')
        axes[i, 3].axis('off')

    plt.suptitle('Best Examples: DKMNet Significantly Outperforms HDMNet', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'best_examples_combined.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {args.output_dir}/best_examples_combined.png")

    # Statistics
    print("\n" + "=" * 70)
    print("Statistics:")
    print("=" * 70)
    improvements = [r['improvement'] * 100 for r in results]
    print(f"Average improvement: {np.mean(improvements):.2f}%")
    print(f"Median improvement: {np.median(improvements):.2f}%")
    print(f"Max improvement: {np.max(improvements):.2f}%")
    print(f"Samples where DKMNet > HDMNet: {sum(1 for x in improvements if x > 0)} / {len(results)} ({sum(1 for x in improvements if x > 0)/len(results)*100:.1f}%)")
    print(f"Samples where DKMNet > HDMNet by >10%: {sum(1 for x in improvements if x > 10)} / {len(results)}")

    # Clean up
    del encoder, hdmnet, dkmnet
    torch.cuda.empty_cache()

    print("\nDone!")


if __name__ == '__main__':
    main()
