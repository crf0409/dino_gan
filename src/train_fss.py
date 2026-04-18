# -*- coding: utf-8 -*-
"""
train_fss.py
Few-Shot Segmentation 训练脚本

使用示例:
CUDA_VISIBLE_DEVICES=0 python -m src.train_fss \
    --encoder dinov3_vits16plus \
    --voc_root dataset_seg/VOCdevkit/VOC2012 \
    --fold 0 \
    --shot 1 \
    --epochs 50 \
    --exp_name EXP-003_fold0
"""

import os
import json
import argparse
import random
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets.pascal_fss import PascalFSSDataset, EpisodeSampler
from .models.encoders.resnet import ResNetEncoder
from .models.encoders.dinov2 import DINOv2Encoder
from .models.decoders.hdmnet import HDMNetDecoder
from .models.decoders.slowfast_decoder import SlowFastDecoder
from .models.decoders.slowfast_v2 import SlowFastDecoderV2
from .models.decoders.slowfast_v3 import SlowFastDecoderV3


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_iou(pred, target, num_classes=2):
    """计算 IoU"""
    ious = []
    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()
        if union > 0:
            ious.append((intersection / union).item())
    return np.mean(ious) if ious else 0.0


class FSSModel(nn.Module):
    """Few-Shot Segmentation 模型"""

    def __init__(self, encoder, decoder, decoder_type='hdmnet'):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.decoder_type = decoder_type

    def forward(self, query_img, support_imgs, support_masks, return_corr=False):
        """
        Args:
            query_img: (B, 3, H, W)
            support_imgs: (B, K, 3, H, W)
            support_masks: (B, K, 1, H, W)
            return_corr: 是否返回相关性图

        Returns:
            对于 hdmnet/slowfast: pred_mask 或 (pred_mask, corr_maps)
            对于 slowfast_v2: (pred_mask, aux_preds) 或 (pred_mask, aux_preds, corr_maps)
        """
        B, K, _, H, W = support_imgs.shape

        # 提取 Query 特征
        query_feats = self.encoder(query_img)
        # 取最后一层特征
        query_feat = query_feats[-1] if isinstance(query_feats, list) else query_feats

        # 提取 Support 特征 (平均多个 shot)
        support_feat_list = []
        for k in range(K):
            s_feats = self.encoder(support_imgs[:, k])
            s_feat = s_feats[-1] if isinstance(s_feats, list) else s_feats
            support_feat_list.append(s_feat)

        # 平均 Support 特征
        support_feat = torch.stack(support_feat_list, dim=0).mean(dim=0)

        # 平均 Support Mask
        support_mask = support_masks.mean(dim=1)  # (B, 1, H, W)

        # 下采样 mask 到特征图大小
        _, _, Hf, Wf = support_feat.shape
        support_mask_down = F.interpolate(
            support_mask, size=(Hf, Wf), mode='nearest'
        )

        # Decoder
        output = self.decoder(
            query_feat, support_feat, support_mask_down, return_corr=return_corr
        )

        return output


def train_one_epoch(model, train_loader, optimizer, device, epoch, decoder_type='hdmnet'):
    """训练一个 epoch"""
    model.train()
    # 但保持 encoder 冻结
    model.encoder.eval()

    total_loss = 0
    total_iou = 0
    num_batches = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")

    for batch in pbar:
        query_img = batch['query_img'].to(device)
        query_mask = batch['query_mask'].to(device)
        support_imgs = batch['support_imgs'].to(device)
        support_masks = batch['support_masks'].to(device)

        optimizer.zero_grad()

        # Forward
        output = model(query_img, support_imgs, support_masks, return_corr=True)

        # 处理不同decoder的输出格式
        if decoder_type == 'slowfast_v2':
            # SlowFast V2 返回 (pred_mask, aux_preds, corr_maps)
            pred_mask, aux_preds, corr_maps = output
        elif decoder_type == 'slowfast_v3':
            # SlowFast V3 返回 (pred_mask, corr_maps)
            pred_mask, corr_maps = output
            aux_preds = None
        else:
            # HDMNet 和 SlowFast V1 返回 (pred_mask, corr_maps)
            pred_mask, corr_maps = output
            aux_preds = None

        # 目标 mask
        target = query_mask.squeeze(1).long()  # (B, H, W)

        # 下采样 target 到预测大小
        _, _, Hp, Wp = pred_mask.shape
        target_down = F.interpolate(
            query_mask, size=(Hp, Wp), mode='nearest'
        ).squeeze(1).long()

        # 分割损失
        if decoder_type == 'slowfast_v2':
            # SlowFast V2 使用内置的损失函数 (包含深度监督)
            loss_seg, loss_dict = model.decoder.compute_loss(pred_mask, aux_preds, target_down, aux_weight=0.4)
        else:
            loss_seg = F.cross_entropy(pred_mask, target_down)

        # 蒸馏损失 (SlowFast V3 不使用蒸馏损失)
        if decoder_type == 'slowfast_v3':
            loss_distill = torch.tensor(0.0, device=device)
        elif decoder_type == 'slowfast_v2':
            loss_distill = model.decoder.compute_distillation_loss(corr_maps, distill_temperature=1.0)
        else:
            loss_distill = model.decoder.compute_distillation_loss(corr_maps)

        # 总损失
        loss = loss_seg + 0.5 * loss_distill

        loss.backward()

        # 梯度裁剪 (对于 SlowFast V2/V3)
        if decoder_type in ['slowfast_v2', 'slowfast_v3']:
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), max_norm=1.0)

        optimizer.step()

        # 计算 IoU
        pred_cls = pred_mask.argmax(dim=1)
        iou = compute_iou(pred_cls.cpu(), target_down.cpu())

        total_loss += loss.item()
        total_iou += iou
        num_batches += 1

        pbar.set_postfix({
            'loss': f'{total_loss/num_batches:.4f}',
            'iou': f'{total_iou/num_batches:.4f}'
        })

    return total_loss / num_batches, total_iou / num_batches


@torch.no_grad()
def evaluate(model, val_loader, device, decoder_type='hdmnet'):
    """评估模型"""
    model.eval()

    total_iou = 0
    num_samples = 0

    for batch in tqdm(val_loader, desc="Evaluating"):
        query_img = batch['query_img'].to(device)
        query_mask = batch['query_mask'].to(device)
        support_imgs = batch['support_imgs'].to(device)
        support_masks = batch['support_masks'].to(device)

        # Forward
        output = model(query_img, support_imgs, support_masks, return_corr=False)

        # 处理不同decoder的输出格式
        if decoder_type == 'slowfast_v2':
            # SlowFast V2 返回 (pred_mask, aux_preds)
            pred_mask, aux_preds = output
        elif decoder_type == 'slowfast_v3':
            # SlowFast V3 只返回 pred_mask
            pred_mask = output
        else:
            pred_mask = output

        # 上采样到原始大小
        _, _, H, W = query_mask.shape
        pred_mask_up = F.interpolate(pred_mask, size=(H, W), mode='bilinear', align_corners=False)

        # 计算 IoU
        pred_cls = pred_mask_up.argmax(dim=1)
        target = query_mask.squeeze(1).long()
        iou = compute_iou(pred_cls.cpu(), target.cpu())

        total_iou += iou
        num_samples += 1

    return total_iou / num_samples


def build_encoder(encoder_name, device):
    """构建 Encoder"""
    if encoder_name.startswith('resnet'):
        encoder = ResNetEncoder(backbone=encoder_name, pretrained=True, freeze=True)
        in_channels = encoder.out_channels[-1]
    elif encoder_name.startswith('dinov'):
        encoder = DINOv2Encoder(model_name=encoder_name, freeze=True)
        in_channels = encoder.embed_dim
    else:
        raise ValueError(f"Unknown encoder: {encoder_name}")

    return encoder.to(device), in_channels


def main():
    parser = argparse.ArgumentParser()

    # 数据
    parser.add_argument('--voc_root', type=str, required=True)
    parser.add_argument('--fold', type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument('--shot', type=int, default=1)
    parser.add_argument('--image_size', type=int, default=473)

    # 模型
    parser.add_argument('--encoder', type=str, default='resnet50',
                        choices=['resnet50', 'resnet101', 'dinov2_vits14', 'dinov2_vitb14',
                                 'dinov3_vits16plus', 'dinov3_vitb16'])
    parser.add_argument('--decoder', type=str, default='hdmnet',
                        choices=['hdmnet', 'slowfast', 'slowfast_v2', 'slowfast_v3'])
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_stages', type=int, default=3)

    # 训练
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)

    # 日志
    parser.add_argument('--log_dir', type=str, default='logs_fss')
    parser.add_argument('--exp_name', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda:0')

    args = parser.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"[Info] Device: {device}")

    # 实验目录
    exp_name = args.exp_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(args.log_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # 保存配置
    config = vars(args)
    config['exp_dir'] = exp_dir
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    print(f"[Info] Experiment: {exp_name}")
    print(f"[Info] Log dir: {exp_dir}")

    # 数据集
    train_dataset = PascalFSSDataset(
        voc_root=args.voc_root,
        fold=args.fold,
        split='train',
        shot=args.shot,
        image_size=args.image_size,
        augment=True
    )

    val_dataset = PascalFSSDataset(
        voc_root=args.voc_root,
        fold=args.fold,
        split='val',
        shot=args.shot,
        image_size=args.image_size,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 构建模型
    print(f"[Info] Building encoder: {args.encoder}")
    encoder, in_channels = build_encoder(args.encoder, device)

    print(f"[Info] Building decoder: {args.decoder} (in_channels={in_channels})")
    if args.decoder == 'hdmnet':
        decoder = HDMNetDecoder(
            in_channels=in_channels,
            hidden_dim=args.hidden_dim,
            num_stages=args.num_stages
        ).to(device)
    elif args.decoder == 'slowfast':
        decoder = SlowFastDecoder(
            in_channels=in_channels,
            hidden_dim=args.hidden_dim,
            num_stages=args.num_stages
        ).to(device)
    elif args.decoder == 'slowfast_v2':
        decoder = SlowFastDecoderV2(
            in_channels=in_channels,
            hidden_dim=args.hidden_dim,
            num_stages=args.num_stages,
            num_heads=8,
            temperature=0.07,
            dropout=0.1
        ).to(device)
    elif args.decoder == 'slowfast_v3':
        decoder = SlowFastDecoderV3(
            in_channels=in_channels,
            hidden_dim=args.hidden_dim,
            num_stages=args.num_stages,
            num_heads=4,
            temperature=0.1,
            dropout=0.2
        ).to(device)
    else:
        raise ValueError(f"Unknown decoder: {args.decoder}")

    model = FSSModel(encoder, decoder, decoder_type=args.decoder)

    # 只优化 decoder 参数
    trainable_params = [p for p in decoder.parameters() if p.requires_grad]
    print(f"[Info] Trainable params: {sum(p.numel() for p in trainable_params):,}")

    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # 学习率调度器 (Poly)
    def poly_lr(epoch):
        return (1 - epoch / args.epochs) ** 0.9

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, poly_lr)

    # 训练日志
    log_path = os.path.join(exp_dir, 'training_log.csv')
    with open(log_path, 'w') as f:
        f.write('epoch,train_loss,train_iou,val_iou,lr,best_iou\n')

    # 训练循环
    best_iou = 0.0

    for epoch in range(1, args.epochs + 1):
        # 训练
        train_loss, train_iou = train_one_epoch(
            model, train_loader, optimizer, device, epoch, decoder_type=args.decoder
        )

        # 验证
        val_iou = evaluate(model, val_loader, device, decoder_type=args.decoder)

        # 更新学习率
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        print(f"\n[Epoch {epoch}] Train Loss: {train_loss:.4f} | "
              f"Train IoU: {train_iou:.4f} | Val IoU: {val_iou:.4f}")

        # 保存最佳模型
        if val_iou > best_iou:
            best_iou = val_iou
            save_path = os.path.join(exp_dir, 'best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': decoder.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'config': config
            }, save_path)
            print(f"[Info] Saved best model (IoU={val_iou:.4f})")

        # 记录日志
        with open(log_path, 'a') as f:
            f.write(f'{epoch},{train_loss:.6f},{train_iou:.6f},'
                    f'{val_iou:.6f},{current_lr:.6f},{best_iou:.6f}\n')

    # 保存最终模型
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': decoder.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_iou': val_iou,
        'config': config
    }, os.path.join(exp_dir, 'final.pth'))

    print(f"\n[Info] Training completed!")
    print(f"[Info] Best Val IoU: {best_iou:.4f}")
    print(f"[Info] Results saved to: {exp_dir}")


if __name__ == '__main__':
    main()
