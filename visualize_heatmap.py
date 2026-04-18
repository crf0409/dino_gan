# -*- coding: utf-8 -*-
"""
可视化脚本 - 生成Encoder特征热力图和Decoder预测结果

使用方法:
CUDA_VISIBLE_DEVICES=0 python visualize_heatmap.py --image_path <path_to_image>
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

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


def load_image(image_path, size=448):
    """加载并预处理图像"""
    img = Image.open(image_path).convert('RGB')
    img = img.resize((size, size), Image.BILINEAR)
    img_np = np.array(img)

    # 归一化
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_tensor = (img_np / 255.0 - mean) / std
    img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).float().unsqueeze(0)

    return img_np, img_tensor


def visualize_encoder_features(encoder, img_tensor, img_np, save_path, device='cuda'):
    """可视化Encoder特征"""
    encoder.eval()
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        features = encoder(img_tensor)[0]  # (1, C, H, W)

    feat = features[0].cpu().numpy()  # (C, H, W)
    C, H, W = feat.shape

    # 创建可视化图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 原图
    axes[0, 0].imshow(img_np)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    # 特征均值热力图
    feat_mean = feat.mean(axis=0)  # (H, W)
    feat_mean = (feat_mean - feat_mean.min()) / (feat_mean.max() - feat_mean.min() + 1e-8)
    axes[0, 1].imshow(feat_mean, cmap='jet')
    axes[0, 1].set_title('Feature Mean Heatmap')
    axes[0, 1].axis('off')

    # 特征标准差热力图
    feat_std = feat.std(axis=0)  # (H, W)
    feat_std = (feat_std - feat_std.min()) / (feat_std.max() - feat_std.min() + 1e-8)
    axes[0, 2].imshow(feat_std, cmap='hot')
    axes[0, 2].set_title('Feature Std Heatmap')
    axes[0, 2].axis('off')

    # PCA可视化 (前3个主成分作为RGB)
    feat_flat = feat.reshape(C, -1).T  # (H*W, C)
    feat_centered = feat_flat - feat_flat.mean(axis=0)
    U, S, Vt = np.linalg.svd(feat_centered, full_matrices=False)
    pca_3 = U[:, :3] @ np.diag(S[:3])  # (H*W, 3)
    pca_3 = pca_3.reshape(H, W, 3)
    pca_3 = (pca_3 - pca_3.min()) / (pca_3.max() - pca_3.min() + 1e-8)
    axes[1, 0].imshow(pca_3)
    axes[1, 0].set_title('PCA RGB Visualization')
    axes[1, 0].axis('off')

    # 特征叠加到原图
    feat_resized = F.interpolate(
        torch.from_numpy(feat_mean).unsqueeze(0).unsqueeze(0).float(),
        size=img_np.shape[:2], mode='bilinear', align_corners=False
    ).squeeze().numpy()

    axes[1, 1].imshow(img_np)
    axes[1, 1].imshow(feat_resized, cmap='jet', alpha=0.5)
    axes[1, 1].set_title('Feature Overlay')
    axes[1, 1].axis('off')

    # 特征直方图
    axes[1, 2].hist(feat.flatten(), bins=100, color='steelblue', alpha=0.7)
    axes[1, 2].set_title('Feature Distribution')
    axes[1, 2].set_xlabel('Feature Value')
    axes[1, 2].set_ylabel('Count')

    plt.suptitle(f'DINOv3 Encoder Features (C={C}, H={H}, W={W})', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved encoder visualization to: {save_path}")


def visualize_decoder_prediction(encoder, decoder, decoder_name,
                                  query_img, query_np, support_img, support_np, support_mask,
                                  save_path, device='cuda'):
    """可视化Decoder预测结果"""
    encoder.eval()
    decoder.eval()

    query_img = query_img.to(device)
    support_img = support_img.to(device)
    support_mask = support_mask.to(device)

    with torch.no_grad():
        query_feat = encoder(query_img)[0]
        support_feat = encoder(support_img)[0]

        if hasattr(decoder, 'forward'):
            pred = decoder(query_feat, support_feat, support_mask)

    # 获取预测mask
    if isinstance(pred, tuple):
        pred = pred[0]
    pred_mask = torch.argmax(pred, dim=1)[0].cpu().numpy()  # (H, W)

    # 创建可视化图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Query图像
    axes[0, 0].imshow(query_np)
    axes[0, 0].set_title('Query Image')
    axes[0, 0].axis('off')

    # Support图像
    axes[0, 1].imshow(support_np)
    axes[0, 1].set_title('Support Image')
    axes[0, 1].axis('off')

    # Support Mask
    support_mask_np = support_mask[0, 0].cpu().numpy()
    axes[0, 2].imshow(support_np)
    axes[0, 2].imshow(support_mask_np, cmap='Reds', alpha=0.5)
    axes[0, 2].set_title('Support Mask')
    axes[0, 2].axis('off')

    # 预测Mask
    axes[1, 0].imshow(pred_mask, cmap='gray')
    axes[1, 0].set_title('Predicted Mask')
    axes[1, 0].axis('off')

    # 预测叠加
    axes[1, 1].imshow(query_np)
    axes[1, 1].imshow(pred_mask, cmap='Greens', alpha=0.5)
    axes[1, 1].set_title('Prediction Overlay')
    axes[1, 1].axis('off')

    # Softmax概率图
    pred_prob = F.softmax(pred, dim=1)[0, 1].cpu().numpy()  # 前景概率
    axes[1, 2].imshow(pred_prob, cmap='jet')
    axes[1, 2].set_title('Foreground Probability')
    axes[1, 2].axis('off')
    # 添加colorbar
    cbar = plt.colorbar(axes[1, 2].images[0], ax=axes[1, 2], fraction=0.046, pad=0.04)
    cbar.set_label('Probability')

    plt.suptitle(f'{decoder_name} Prediction', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved decoder visualization to: {save_path}")


def create_synthetic_mask(img_size=448):
    """创建合成mask (中心区域)"""
    mask = np.zeros((img_size, img_size), dtype=np.float32)
    # 在中心创建一个圆形mask
    center = img_size // 2
    radius = img_size // 4
    y, x = np.ogrid[:img_size, :img_size]
    dist = np.sqrt((x - center)**2 + (y - center)**2)
    mask[dist <= radius] = 1.0
    return torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description='Visualize encoder and decoder')
    parser.add_argument('--image_path', type=str, default=None, help='Path to input image')
    parser.add_argument('--support_path', type=str, default=None, help='Path to support image')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device')
    parser.add_argument('--output_dir', type=str, default='visualizations', help='Output directory')
    parser.add_argument('--img_size', type=int, default=448, help='Image size')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    print("Loading encoder...")
    encoder = DINOv2Encoder(model_name='dinov3_vits16plus', freeze=True).to(device)
    in_channels = encoder.embed_dim

    # 使用示例图像或随机图像
    if args.image_path and os.path.exists(args.image_path):
        query_np, query_tensor = load_image(args.image_path, args.img_size)
    else:
        # 使用项目中的示例图像
        example_images = [
            'test_ye.jpeg',
            'dataset/Blueberry Fruit Detection Dataset/Blueberry Fruit Detection Dataset/OPENset_train_N79/train/images/'
        ]
        found = False
        for img_path in example_images:
            full_path = os.path.join(os.path.dirname(__file__), img_path)
            if os.path.exists(full_path):
                if os.path.isdir(full_path):
                    files = [f for f in os.listdir(full_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
                    if files:
                        full_path = os.path.join(full_path, files[0])
                if os.path.isfile(full_path):
                    query_np, query_tensor = load_image(full_path, args.img_size)
                    print(f"Using image: {full_path}")
                    found = True
                    break

        if not found:
            print("No image found, using random tensor")
            query_np = np.random.randint(0, 255, (args.img_size, args.img_size, 3), dtype=np.uint8)
            query_tensor = torch.randn(1, 3, args.img_size, args.img_size)

    # Support图像 (使用同一张或随机)
    if args.support_path and os.path.exists(args.support_path):
        support_np, support_tensor = load_image(args.support_path, args.img_size)
    else:
        support_np, support_tensor = query_np.copy(), query_tensor.clone()

    # 创建合成mask
    support_mask = create_synthetic_mask(args.img_size)

    # ========== Encoder可视化 ==========
    print("\nVisualizing Encoder features...")
    visualize_encoder_features(
        encoder, query_tensor, query_np,
        os.path.join(args.output_dir, 'encoder_features.png'),
        device
    )

    # ========== Decoder可视化 ==========
    # HDMNet
    print("\nVisualizing HDMNet prediction...")
    hdmnet = HDMNetDecoder(in_channels=in_channels).to(device)
    hdmnet.eval()
    visualize_decoder_prediction(
        encoder, hdmnet, 'HDMNet',
        query_tensor, query_np, support_tensor, support_np, support_mask,
        os.path.join(args.output_dir, 'hdmnet_prediction.png'),
        device
    )
    del hdmnet
    torch.cuda.empty_cache()

    # DKMNet
    print("\nVisualizing DKMNet prediction...")
    dkmnet = SlowFastDecoderV3(in_channels=in_channels).to(device)
    dkmnet.eval()
    visualize_decoder_prediction(
        encoder, dkmnet, 'DKMNet',
        query_tensor, query_np, support_tensor, support_np, support_mask,
        os.path.join(args.output_dir, 'dkmnet_prediction.png'),
        device
    )

    print(f"\nVisualization complete! Results saved to: {args.output_dir}/")
    print("Files:")
    print("  - encoder_features.png")
    print("  - hdmnet_prediction.png")
    print("  - dkmnet_prediction.png")


if __name__ == '__main__':
    main()
