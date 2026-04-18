# -*- coding: utf-8 -*-
"""
train_e2e.py
端到端训练脚本 - DINO特征提取 + 检测/分割头部训练一体化

使用示例：

1. VOC数据集训练 (推荐):
CUDA_VISIBLE_DEVICES=0 python -m src.train_e2e \
  --voc_root 'dataset_seg/VOCdevkit/VOC2012' \
  --model_name dinov3_vits16plus \
  --image_size 512 \
  --epochs 50 \
  --binary_mode \
  --augment

2. YOLO格式数据集:
CUDA_VISIBLE_DEVICES=0 python -m src.train_e2e \
  --train_images 'dataset/images/train' \
  --train_labels 'dataset/labels/train' \
  --valid_images 'dataset/images/val' \
  --valid_labels 'dataset/labels/val' \
  --model_name dinov3_vits16plus \
  --epochs 50

3. NPZ格式（兼容旧数据）：
CUDA_VISIBLE_DEVICES=0 python -m src.train_e2e \
  --train_npz 'path/to/train_dino_dataset.npz' \
  --valid_npz 'path/to/valid_dino_dataset.npz' \
  --epochs 50
"""

import os
import json
import argparse
import numpy as np
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .models import PatchAnchorHead, decode_boxes
from .dino_backbone import DinoBackbone, DinoWithHead, MODEL_DIMS
from .dataset import DinoNPZDataset
from .dataset_e2e import ImageFolderDataset, COCODataset, VOCSegmentationDataset, infer_num_classes_from_folder
from .losses import sigmoid_focal_loss, iou_loss_xywh, bce_dice_loss
from .utils import infer_num_classes, bbox_iou_xyxy


class EndToEndTrainer:
    """端到端训练器"""

    def __init__(self, model, device, lr=1e-3, use_backbone=True):
        self.model = model.to(device)
        self.device = device
        self.use_backbone = use_backbone

        # 只优化可训练的参数
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = optim.Adam(trainable_params, lr=lr)

        print(f"[Trainer] 可训练参数数量: {sum(p.numel() for p in trainable_params):,}")

    def train_step(self, batch):
        """单个训练步骤"""
        self.model.train()

        if self.use_backbone:
            # 端到端模式：输入是图像
            images = batch['image'].unsqueeze(0).to(self.device)
        else:
            # 特征模式：输入是预提取的特征
            images = batch['feats'].unsqueeze(0).to(self.device)

        obj_t = batch['obj'].unsqueeze(0).to(self.device)
        cls_t = batch['cls'].unsqueeze(0).to(self.device)
        box_t = batch['box'].unsqueeze(0).to(self.device)
        seg_mask = batch['seg_mask'].unsqueeze(0).to(self.device)
        aux = batch['aux']

        Hp, Wp, new_h, new_w, stride = [int(x) for x in aux.tolist()]

        self.optimizer.zero_grad()

        # Forward pass
        det_obj, det_cls, det_box, seg_logit = self.model(images)

        # Object loss
        loss_obj = sigmoid_focal_loss(det_obj, obj_t)

        # Classification loss
        loss_cls = sigmoid_focal_loss(det_cls, cls_t)

        # Box IoU loss (only for positive samples)
        pos_mask = obj_t.squeeze(1) > 0.5

        if pos_mask.any():
            pred_abs = decode_boxes(det_box, stride, Hp, Wp, self.device)

            tx_t, ty_t, tw_t, th_t = box_t[:, 0], box_t[:, 1], box_t[:, 2], box_t[:, 3]

            grid_y = torch.arange(Hp, dtype=torch.float32, device=self.device).view(1, -1, 1)
            grid_x = torch.arange(Wp, dtype=torch.float32, device=self.device).view(1, 1, -1)
            gx = grid_x.expand(1, Hp, Wp)
            gy = grid_y.expand(1, Hp, Wp)

            cx_t = (tx_t + gx) * stride
            cy_t = (ty_t + gy) * stride
            w_t = tw_t * stride
            h_t = th_t * stride
            gt_abs = torch.stack([cx_t, cy_t, w_t, h_t], dim=1)

            pred_abs_hwc = pred_abs.permute(0, 2, 3, 1)
            gt_abs_hwc = gt_abs.permute(0, 2, 3, 1)

            pred_pos = pred_abs_hwc[pos_mask]
            gt_pos = gt_abs_hwc[pos_mask]

            loss_box = iou_loss_xywh(pred_pos, gt_pos)
        else:
            loss_box = torch.tensor(0.0, device=self.device)

        # Segmentation loss
        loss_seg = bce_dice_loss(seg_logit, seg_mask)

        # Total loss
        loss = loss_obj + loss_cls + loss_box + loss_seg

        # Backward pass
        loss.backward()
        self.optimizer.step()

        return {
            'loss': loss.item(),
            'loss_obj': loss_obj.item(),
            'loss_cls': loss_cls.item(),
            'loss_box': loss_box.item() if isinstance(loss_box, torch.Tensor) else loss_box,
            'loss_seg': loss_seg.item()
        }


class EndToEndEvaluator:
    """端到端评估器"""

    def __init__(self, model, device, use_backbone=True, iou_thr=0.5, conf_thr=0.05, nms_iou=0.5, max_det=300):
        self.model = model
        self.device = device
        self.use_backbone = use_backbone
        self.iou_thr = iou_thr
        self.conf_thr = conf_thr
        self.nms_iou = nms_iou
        self.max_det = max_det

    @staticmethod
    def _pixel_ap(prob_map, gt_bin):
        y = gt_bin.reshape(-1).astype(np.uint8)
        s = prob_map.reshape(-1).astype(np.float32)
        pos = int(y.sum())
        if pos == 0:
            return None

        order = np.argsort(-s, kind='mergesort')
        y_sorted = y[order]
        tp = np.cumsum(y_sorted, dtype=np.float64)
        fp = np.cumsum(1 - y_sorted, dtype=np.float64)
        recall = tp / (pos + 1e-12)
        precision = tp / np.maximum(1.0, tp + fp)
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0]))
        for i in range(mpre.size - 2, -1, -1):
            if mpre[i] < mpre[i + 1]:
                mpre[i] = mpre[i + 1]
        ap = np.sum((mrec[1:] - mrec[:-1]) * mpre[1:])
        return float(ap)

    def _predict_single(self, batch, patch_size):
        self.model.eval()
        aux = batch['aux']
        _, _, new_h, new_w, stride = [int(x) for x in aux.tolist()]

        with torch.no_grad():
            if self.use_backbone:
                x = batch['image'].unsqueeze(0).to(self.device)
            else:
                x = batch['feats'].unsqueeze(0).to(self.device)

            det_obj, det_cls, det_box, seg_logit = self.model(x)

            # 使用实际的tensor维度而不是预计算的Hp, Wp
            actual_Hp = det_box.shape[2]
            actual_Wp = det_box.shape[3]

            seg_prob = torch.sigmoid(seg_logit[0]).cpu().numpy()[0]
            obj = torch.sigmoid(det_obj[0]).cpu().numpy()[0]
            cls = torch.sigmoid(det_cls[0]).cpu().numpy()
            cls = cls.transpose(1, 2, 0)
            score_map = obj[..., None] * cls

            boxes_abs = decode_boxes(det_box[0], patch_size, actual_Hp, actual_Wp, self.device)
            boxes_abs = boxes_abs.cpu().numpy()

            Hp_, Wp_, K = score_map.shape
            scores = score_map.reshape(-1)
            order = np.argsort(-scores)
            ys, xs, ks = np.unravel_index(order, (Hp_, Wp_, K))
            keep = scores[order] > self.conf_thr
            ys, xs, ks = ys[keep], xs[keep], ks[keep]

            if ys.size == 0:
                return np.zeros((0, 4)), np.zeros((0,)), seg_prob

            boxes_abs_hwc = boxes_abs.transpose(1, 2, 0)
            boxes_cxcywh = boxes_abs_hwc[ys, xs, :]

            xyxy = np.zeros_like(boxes_cxcywh)
            xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
            xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
            xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
            xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
            scores_sorted = scores[order][keep]

            from torchvision.ops import nms
            boxes_tensor = torch.from_numpy(xyxy).float()
            scores_tensor = torch.from_numpy(scores_sorted).float()
            sel = nms(boxes_tensor, scores_tensor, self.nms_iou)
            sel = sel[:self.max_det].numpy()

            xyxy = xyxy[sel]
            scores_sorted = scores_sorted[sel]

            return xyxy, scores_sorted, seg_prob

    def evaluate(self, dataset, patch_size):
        iou_list = []
        seg_ap_list = []
        all_scores = []
        all_matches = []
        num_gt_all = 0
        det_iou_tp = []

        for i in tqdm(range(len(dataset)), desc="Evaluating"):
            batch = dataset[i]
            obj = batch['obj'].numpy()
            box = batch['box'].numpy()
            seg_mask = batch['seg_mask'].numpy()[0]
            aux = batch['aux']

            Hp, Wp, new_h, new_w, stride = [int(x) for x in aux.tolist()]

            xyxy_pred, scores_pred, seg_prob = self._predict_single(batch, patch_size)

            seg_bin = (seg_prob >= 0.5).astype(np.uint8)
            gt_bin = seg_mask.astype(np.uint8)
            inter = (seg_bin & gt_bin).sum()
            union = (seg_bin | gt_bin).sum() + 1e-6
            iou_list.append(inter / union)

            ap_pix = self._pixel_ap(seg_prob, gt_bin)
            if ap_pix is not None:
                seg_ap_list.append(ap_pix)

            obj_np = obj[0]
            box_np = box.transpose(1, 2, 0)

            gt_xyxy = []
            for gi in range(Hp):
                for gj in range(Wp):
                    if obj_np[gi, gj] > 0.5:
                        tx, ty, tw, th = box_np[gi, gj, :]
                        cx = (tx + gj) * stride
                        cy = (ty + gi) * stride
                        w = tw * stride
                        h = th * stride
                        gt_xyxy.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

            gt_xyxy = np.array(gt_xyxy, dtype=np.float32) if len(gt_xyxy) > 0 else np.zeros((0, 4), dtype=np.float32)
            num_gt_all += len(gt_xyxy)

            if len(xyxy_pred) == 0:
                continue

            if len(gt_xyxy) == 0:
                all_scores += list(scores_pred)
                all_matches += [0 for _ in range(len(scores_pred))]
                continue

            ious = bbox_iou_xyxy(xyxy_pred.astype(np.float32), gt_xyxy.astype(np.float32))
            taken_gt = set()
            for j in range(len(scores_pred)):
                k = int(np.argmax(ious[j]))
                iou = float(ious[j, k])
                all_scores.append(float(scores_pred[j]))
                if iou >= self.iou_thr and k not in taken_gt:
                    all_matches.append(1)
                    det_iou_tp.append(iou)
                    taken_gt.add(k)
                else:
                    all_matches.append(0)

        miou = float(np.mean(iou_list)) if iou_list else 0.0
        seg_map = float(np.mean(seg_ap_list)) if seg_ap_list else 0.0

        if len(all_scores) == 0:
            map50 = 0.0
        else:
            order = np.argsort(-np.asarray(all_scores))
            tp = np.asarray(all_matches)[order].astype(np.float32)
            fp = 1.0 - tp
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recall = tp_cum / max(1, num_gt_all)
            precision = tp_cum / np.maximum(1, tp_cum + fp_cum)
            for i in range(len(precision) - 2, -1, -1):
                precision[i] = max(precision[i], precision[i + 1])
            map50 = 0.0
            rec_points = np.concatenate(([0.0], recall, [1.0]))
            prec_points = np.concatenate(([1.0], precision, [0.0]))
            for i in range(len(rec_points) - 1):
                map50 += (rec_points[i + 1] - rec_points[i]) * prec_points[i + 1]
            map50 = float(map50)

        det_iou = float(np.mean(det_iou_tp)) if det_iou_tp else 0.0

        return miou, map50, det_iou, seg_map


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # 数据源选择
    data_group = parser.add_argument_group('Data Source')
    data_group.add_argument("--voc_root", type=str, default=None,
                            help="VOC数据集根目录 (VOCdevkit/VOC2012)")
    data_group.add_argument("--train_npz", type=str, default=None, help="预提取特征的NPZ文件（旧模式）")
    data_group.add_argument("--valid_npz", type=str, default=None)
    data_group.add_argument("--train_images", type=str, default=None, help="训练图像文件夹（端到端模式）")
    data_group.add_argument("--train_labels", type=str, default=None, help="训练标注文件夹（YOLO格式）")
    data_group.add_argument("--valid_images", type=str, default=None, help="验证图像文件夹")
    data_group.add_argument("--valid_labels", type=str, default=None, help="验证标注文件夹")
    data_group.add_argument("--binary_mode", action="store_true",
                            help="二分类模式（前景/背景），用于VOC分割")

    # DINO配置
    dino_group = parser.add_argument_group('DINO Backbone')
    dino_group.add_argument("--model_name", type=str, default="dinov3_vits16plus",
                            choices=list(MODEL_DIMS.keys()), help="DINO模型名称")
    dino_group.add_argument("--dinov3_repo", type=str,
                            default="/home/siton02/md0/crf/dino_gan/dinov3-main")
    dino_group.add_argument("--weights_dir", type=str,
                            default="/home/siton02/md0/crf/dino_gan/dino_model/models")
    dino_group.add_argument("--freeze_backbone", action="store_true", default=True,
                            help="冻结DINO backbone")
    dino_group.add_argument("--unfreeze_backbone", dest="freeze_backbone", action="store_false",
                            help="不冻结DINO backbone（微调模式）")

    # 训练配置
    train_group = parser.add_argument_group('Training')
    train_group.add_argument("--image_size", type=int, default=512)
    train_group.add_argument("--epochs", type=int, default=50)
    train_group.add_argument("--lr", type=float, default=1e-3)
    train_group.add_argument("--num_classes", type=int, default=-1, help="<=0时自动推断")
    train_group.add_argument("--augment", action="store_true")
    train_group.add_argument("--save_path", type=str, default="model_e2e.pth")
    train_group.add_argument("--log_dir", type=str, default="logs", help="日志保存目录")
    train_group.add_argument("--exp_name", type=str, default=None, help="实验名称，默认使用时间戳")
    train_group.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Info] Using device: {device}")

    # 确定使用哪种数据源
    use_npz = args.train_npz is not None
    use_e2e = args.train_images is not None
    use_voc = args.voc_root is not None

    if not use_npz and not use_e2e and not use_voc:
        raise ValueError("必须指定 --voc_root, --train_npz 或 --train_images")

    # 获取patch_size
    if "14" in args.model_name:
        patch_size = 14
    else:
        patch_size = 16

    # 创建数据集
    if use_voc:
        print("\n" + "=" * 60)
        print("VOC分割数据集训练模式 (DINO + Head)")
        print("=" * 60)

        # VOC类别数
        if args.binary_mode:
            args.num_classes = 1
        else:
            args.num_classes = 21  # VOC有21类（含背景）

        train_ds = VOCSegmentationDataset(
            voc_root=args.voc_root,
            split='train',
            image_size=args.image_size,
            patch_size=patch_size,
            num_classes=args.num_classes if not args.binary_mode else 21,
            augment=args.augment,
            binary_mode=args.binary_mode
        )

        valid_ds = VOCSegmentationDataset(
            voc_root=args.voc_root,
            split='val',
            image_size=args.image_size,
            patch_size=patch_size,
            num_classes=args.num_classes if not args.binary_mode else 21,
            augment=False,
            binary_mode=args.binary_mode
        )

        in_channels = MODEL_DIMS[args.model_name]
        use_backbone = True

    elif use_e2e:
        print("\n" + "=" * 60)
        print("端到端训练模式 (DINO + Head)")
        print("=" * 60)

        # 自动推断类别数
        if args.num_classes <= 0 and args.train_labels:
            args.num_classes = infer_num_classes_from_folder(args.train_labels)
            print(f"[Info] 自动推断 num_classes = {args.num_classes}")
        elif args.num_classes <= 0:
            args.num_classes = 1

        train_ds = ImageFolderDataset(
            images_dir=args.train_images,
            labels_dir=args.train_labels,
            image_size=args.image_size,
            patch_size=patch_size,
            num_classes=args.num_classes,
            augment=args.augment
        )

        valid_ds = None
        if args.valid_images:
            valid_ds = ImageFolderDataset(
                images_dir=args.valid_images,
                labels_dir=args.valid_labels,
                image_size=args.image_size,
                patch_size=patch_size,
                num_classes=args.num_classes,
                augment=False
            )

        in_channels = MODEL_DIMS[args.model_name]
        use_backbone = True

    else:
        print("\n" + "=" * 60)
        print("特征训练模式 (预提取NPZ)")
        print("=" * 60)

        if args.num_classes <= 0:
            args.num_classes = infer_num_classes(args.train_npz)
            print(f"[Info] 自动推断 num_classes = {args.num_classes}")

        # 获取输入通道数
        data = np.load(args.train_npz, allow_pickle=False)
        sample_key = [k[:-9] for k in data.files if k.endswith("_features")][0]
        sample_feats = data[f"{sample_key}_features"]
        in_channels = sample_feats.shape[-1]

        train_ds = DinoNPZDataset(
            args.train_npz,
            image_size=args.image_size,
            patch_size=patch_size,
            num_classes=args.num_classes,
            augment=args.augment
        )

        valid_ds = None
        if args.valid_npz:
            valid_ds = DinoNPZDataset(
                args.valid_npz,
                image_size=args.image_size,
                patch_size=patch_size,
                num_classes=args.num_classes,
                augment=False
            )

        use_backbone = False

    print(f"[Info] 训练集样本数: {len(train_ds)}")
    if valid_ds:
        print(f"[Info] 验证集样本数: {len(valid_ds)}")
    print(f"[Info] 输入通道数: {in_channels}")
    print(f"[Info] 类别数: {args.num_classes}")
    print(f"[Info] Patch size: {patch_size}")

    # 创建模型
    head = PatchAnchorHead(
        in_channels=in_channels,
        num_classes=args.num_classes,
        patch_size=patch_size
    )

    if use_backbone:
        model = DinoWithHead(
            head=head,
            model_name=args.model_name,
            dinov3_repo=args.dinov3_repo,
            weights_dir=args.weights_dir,
            freeze_backbone=args.freeze_backbone,
            device=str(device)
        )
        print(f"[Info] DINO模型: {args.model_name}")
        print(f"[Info] Backbone冻结: {args.freeze_backbone}")
    else:
        model = head

    # 创建训练器和评估器
    trainer = EndToEndTrainer(model, device, lr=args.lr, use_backbone=use_backbone)
    evaluator = EndToEndEvaluator(model, device, use_backbone=use_backbone) if valid_ds else None

    # ========== 实验日志初始化 ==========
    exp_name = args.exp_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(args.log_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # 保存实验配置
    config = {
        'exp_name': exp_name,
        'start_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model_name': args.model_name if use_backbone else 'head_only',
        'freeze_backbone': args.freeze_backbone if use_backbone else None,
        'image_size': args.image_size,
        'patch_size': patch_size,
        'num_classes': args.num_classes,
        'in_channels': in_channels,
        'epochs': args.epochs,
        'lr': args.lr,
        'augment': args.augment,
        'binary_mode': args.binary_mode if hasattr(args, 'binary_mode') else False,
        'train_samples': len(train_ds),
        'valid_samples': len(valid_ds) if valid_ds else 0,
        'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'device': str(device),
        'save_path': args.save_path,
    }
    config_path = os.path.join(exp_dir, 'config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # 训练日志文件
    log_path = os.path.join(exp_dir, 'training_log.csv')
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write('epoch,loss,loss_obj,loss_cls,loss_box,loss_seg,val_miou,val_seg_map,val_map50,val_det_iou,best_miou\n')

    print(f"\n[Log] 实验目录: {exp_dir}")
    print(f"[Log] 配置文件: {config_path}")
    print(f"[Log] 训练日志: {log_path}\n")

    # 训练循环
    best_miou = 0.0
    for ep in range(1, args.epochs + 1):
        logs = []
        pbar = tqdm(range(len(train_ds)), desc=f"Epoch {ep}/{args.epochs}")

        for i in pbar:
            batch = train_ds[i]
            out = trainer.train_step(batch)
            logs.append(out)
            pbar.set_postfix({k: f"{np.mean([d[k] for d in logs]):.4f}" for k in out.keys()})

        # 计算epoch平均loss
        epoch_loss = {k: float(np.mean([d[k] for d in logs])) for k in logs[0].keys()}

        # 验证
        val_miou, val_map50, val_diou, val_seg_map = 0.0, 0.0, 0.0, 0.0
        if valid_ds and evaluator:
            val_miou, val_map50, val_diou, val_seg_map = evaluator.evaluate(valid_ds, patch_size)
            print(f"\n[Valid] Seg mIoU={val_miou:.4f} | Seg mAP(pixels)={val_seg_map:.4f} | "
                  f"Det mAP@0.5={val_map50:.4f} | Det mean IoU(TP)={val_diou:.4f}\n")

            # 保存最佳模型
            if val_miou > best_miou:
                best_miou = val_miou
                save_dict = {
                    'epoch': ep,
                    'model_state_dict': model.state_dict() if not use_backbone else model.head.state_dict(),
                    'optimizer_state_dict': trainer.optimizer.state_dict(),
                    'miou': val_miou,
                    'map50': val_map50,
                    'num_classes': args.num_classes,
                    'in_channels': in_channels,
                    'patch_size': patch_size,
                    'model_name': args.model_name if use_backbone else None,
                    'use_backbone': use_backbone
                }
                torch.save(save_dict, args.save_path)
                print(f"[Info] 保存最佳模型 -> {args.save_path} (mIoU={val_miou:.4f})")
        else:
            # 没有验证集时每个epoch保存
            save_dict = {
                'epoch': ep,
                'model_state_dict': model.state_dict() if not use_backbone else model.head.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'num_classes': args.num_classes,
                'in_channels': in_channels,
                'patch_size': patch_size,
                'model_name': args.model_name if use_backbone else None,
                'use_backbone': use_backbone
            }
            torch.save(save_dict, args.save_path)

        # ========== 记录本轮日志 ==========
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(f"{ep},{epoch_loss['loss']:.6f},{epoch_loss['loss_obj']:.6f},"
                    f"{epoch_loss['loss_cls']:.6f},{epoch_loss['loss_box']:.6f},"
                    f"{epoch_loss['loss_seg']:.6f},{val_miou:.6f},{val_seg_map:.6f},"
                    f"{val_map50:.6f},{val_diou:.6f},{best_miou:.6f}\n")

    # 保存最终结果摘要
    summary = {
        'end_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'total_epochs': args.epochs,
        'best_miou': best_miou,
        'final_loss': epoch_loss['loss'],
    }
    summary_path = os.path.join(exp_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Info] 训练完成!")
    print(f"[Info] 实验目录: {exp_dir}")
    if valid_ds:
        print(f"[Info] 最佳 mIoU: {best_miou:.4f}")


if __name__ == "__main__":
    main()
