# -*- coding: utf-8 -*-
"""
train.py
PyTorch版本的训练脚本

使用示例：
CUDA_VISIBLE_DEVICES=3 python -m pytorch_code.train \
  --train_npz '/home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/train_dino_dataset.npz' \
  --valid_npz '/home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/valid_dino_dataset.npz' \
  --image_size 768 \
  --patch_size 16 \
  --epochs 5 \
  --lr 1e-3 \
  --augment
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .models import PatchAnchorHead, decode_boxes
from .dataset import DinoNPZDataset, collate_fn_single
from .losses import sigmoid_focal_loss, iou_loss_xywh, bce_dice_loss
from .utils import infer_num_classes, bbox_iou_xyxy


class Trainer:
    def __init__(self, model, device, lr=1e-3):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=lr)

    def train_step(self, batch):
        """单个训练步骤"""
        self.model.train()

        feats = batch['feats'].unsqueeze(0).to(self.device)  # (1, C, Hp, Wp)
        obj_t = batch['obj'].unsqueeze(0).to(self.device)    # (1, 1, Hp, Wp)
        cls_t = batch['cls'].unsqueeze(0).to(self.device)    # (1, K, Hp, Wp)
        box_t = batch['box'].unsqueeze(0).to(self.device)    # (1, 4, Hp, Wp)
        seg_mask = batch['seg_mask'].unsqueeze(0).to(self.device)  # (1, 1, H', W')
        aux = batch['aux']

        Hp, Wp, new_h, new_w, stride = [int(x) for x in aux.tolist()]

        self.optimizer.zero_grad()

        # Forward pass
        det_obj, det_cls, det_box, seg_logit = self.model(feats)

        # Object loss
        loss_obj = sigmoid_focal_loss(det_obj, obj_t)

        # Classification loss
        loss_cls = sigmoid_focal_loss(det_cls, cls_t)

        # Box IoU loss (only for positive samples)
        pos_mask = obj_t.squeeze(1) > 0.5  # (1, Hp, Wp)

        if pos_mask.any():
            pred_abs = decode_boxes(det_box, stride, Hp, Wp, self.device)  # (1, 4, Hp, Wp)

            # Decode target boxes to absolute coordinates
            tx_t, ty_t, tw_t, th_t = box_t[:, 0], box_t[:, 1], box_t[:, 2], box_t[:, 3]

            grid_y = torch.arange(Hp, dtype=torch.float32, device=self.device).view(1, -1, 1)
            grid_x = torch.arange(Wp, dtype=torch.float32, device=self.device).view(1, 1, -1)
            gx = grid_x.expand(1, Hp, Wp)
            gy = grid_y.expand(1, Hp, Wp)

            cx_t = (tx_t + gx) * stride
            cy_t = (ty_t + gy) * stride
            w_t = tw_t * stride
            h_t = th_t * stride
            gt_abs = torch.stack([cx_t, cy_t, w_t, h_t], dim=1)  # (1, 4, Hp, Wp)

            # (1, 4, Hp, Wp) -> (1, Hp, Wp, 4)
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


class ValEvaluator:
    """验证评估器"""
    def __init__(self, model, device, iou_thr=0.5, conf_thr=0.05, nms_iou=0.5, max_det=300):
        self.model = model
        self.device = device
        self.iou_thr = iou_thr
        self.conf_thr = conf_thr
        self.nms_iou = nms_iou
        self.max_det = max_det

    @staticmethod
    def _pixel_ap(prob_map, gt_bin):
        """计算单张图的像素级 AP"""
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

    def _predict_single(self, feats, aux):
        """单样本预测"""
        self.model.eval()
        Hp, Wp, new_h, new_w, stride = [int(x) for x in aux.tolist()]

        with torch.no_grad():
            x = feats.unsqueeze(0).to(self.device)
            det_obj, det_cls, det_box, seg_logit = self.model(x)

            seg_prob = torch.sigmoid(seg_logit[0]).cpu().numpy()[0]  # (H', W')

            obj = torch.sigmoid(det_obj[0]).cpu().numpy()[0]  # (Hp, Wp)
            cls = torch.sigmoid(det_cls[0]).cpu().numpy()  # (K, Hp, Wp)

            # (K, Hp, Wp) -> (Hp, Wp, K)
            cls = cls.transpose(1, 2, 0)
            score_map = obj[..., None] * cls  # (Hp, Wp, K)

            boxes_abs = decode_boxes(det_box[0], stride, Hp, Wp, self.device)
            boxes_abs = boxes_abs.cpu().numpy()  # (4, Hp, Wp)

            Hp_, Wp_, K = score_map.shape
            scores = score_map.reshape(-1)
            order = np.argsort(-scores)
            ys, xs, ks = np.unravel_index(order, (Hp_, Wp_, K))
            keep = scores[order] > self.conf_thr
            ys, xs, ks = ys[keep], xs[keep], ks[keep]

            if ys.size == 0:
                return np.zeros((0, 4)), np.zeros((0,)), seg_prob

            # (4, Hp, Wp) -> (Hp, Wp, 4)
            boxes_abs_hwc = boxes_abs.transpose(1, 2, 0)
            boxes_cxcywh = boxes_abs_hwc[ys, xs, :]

            xyxy = np.zeros_like(boxes_cxcywh)
            xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
            xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
            xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
            xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
            scores_sorted = scores[order][keep]

            # NMS using torchvision
            from torchvision.ops import nms
            boxes_tensor = torch.from_numpy(xyxy).float()
            scores_tensor = torch.from_numpy(scores_sorted).float()
            sel = nms(boxes_tensor, scores_tensor, self.nms_iou)
            sel = sel[:self.max_det].numpy()

            xyxy = xyxy[sel]
            scores_sorted = scores_sorted[sel]

            return xyxy, scores_sorted, seg_prob

    def evaluate(self, dataset):
        """评估整个数据集"""
        iou_list = []
        seg_ap_list = []
        all_scores = []
        all_matches = []
        num_gt_all = 0
        det_iou_tp = []

        for i in range(len(dataset)):
            batch = dataset[i]
            feats = batch['feats']
            obj = batch['obj'].numpy()
            box = batch['box'].numpy()
            seg_mask = batch['seg_mask'].numpy()[0]
            aux = batch['aux']

            Hp, Wp, new_h, new_w, stride = [int(x) for x in aux.tolist()]

            xyxy_pred, scores_pred, seg_prob = self._predict_single(feats, aux)

            # Segmentation mIoU
            seg_bin = (seg_prob >= 0.5).astype(np.uint8)
            gt_bin = seg_mask.astype(np.uint8)
            inter = (seg_bin & gt_bin).sum()
            union = (seg_bin | gt_bin).sum() + 1e-6
            iou_list.append(inter / union)

            # Segmentation pixel-AP
            ap_pix = self._pixel_ap(seg_prob, gt_bin)
            if ap_pix is not None:
                seg_ap_list.append(ap_pix)

            # Build GT boxes from per-cell targets
            # obj: (1, Hp, Wp), box: (4, Hp, Wp)
            obj_np = obj[0]  # (Hp, Wp)
            box_np = box.transpose(1, 2, 0)  # (Hp, Wp, 4)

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

            # Detection AP@0.5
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

        # Summary
        miou = float(np.mean(iou_list)) if iou_list else 0.0
        seg_map = float(np.mean(seg_ap_list)) if seg_ap_list else 0.0

        # Detection mAP@0.5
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
    parser.add_argument("--train_npz", required=True)
    parser.add_argument("--valid_npz", required=True)
    parser.add_argument("--image_size", type=int, default=768)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_classes", type=int, default=-1, help="<=0 时自动推断")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--save_path", type=str, default="patch_head_pytorch.pth")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Info] Using device: {device}")

    if args.num_classes <= 0:
        args.num_classes = infer_num_classes(args.train_npz)
        print(f"[Info] 自动推断 num_classes = {args.num_classes}")

    # 获取输入通道数
    data = np.load(args.train_npz, allow_pickle=False)
    sample_key = [k[:-9] for k in data.files if k.endswith("_features")][0]
    sample_feats = data[f"{sample_key}_features"]
    in_channels = sample_feats.shape[-1]
    print(f"[Info] 输入通道数 = {in_channels}")

    # 创建数据集
    train_ds = DinoNPZDataset(
        args.train_npz,
        image_size=args.image_size,
        patch_size=args.patch_size,
        num_classes=args.num_classes,
        augment=args.augment
    )
    valid_ds = DinoNPZDataset(
        args.valid_npz,
        image_size=args.image_size,
        patch_size=args.patch_size,
        num_classes=args.num_classes,
        augment=False
    )

    print(f"[Info] 训练集样本数: {len(train_ds)}")
    print(f"[Info] 验证集样本数: {len(valid_ds)}")

    # 创建模型
    model = PatchAnchorHead(
        in_channels=in_channels,
        num_classes=args.num_classes,
        patch_size=args.patch_size
    )

    # 创建训练器和评估器
    trainer = Trainer(model, device, lr=args.lr)
    evaluator = ValEvaluator(model, device)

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

        # 验证
        miou, map50, diou, seg_map = evaluator.evaluate(valid_ds)
        print(f"\n[Valid] Seg mIoU={miou:.4f} | Seg mAP(pixels)={seg_map:.4f} | "
              f"Det mAP@0.5={map50:.4f} | Det mean IoU(TP)={diou:.4f}\n")

        # 保存最佳模型
        if miou > best_miou:
            best_miou = miou
            torch.save({
                'epoch': ep,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'miou': miou,
                'map50': map50,
                'num_classes': args.num_classes,
                'in_channels': in_channels,
                'patch_size': args.patch_size
            }, args.save_path)
            print(f"[Info] 保存最佳模型 -> {args.save_path} (mIoU={miou:.4f})")

    print(f"\n[Info] 训练完成! 最佳 mIoU: {best_miou:.4f}")


if __name__ == "__main__":
    main()
