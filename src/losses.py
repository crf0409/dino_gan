# -*- coding: utf-8 -*-
"""
losses.py
PyTorch版本的损失函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sigmoid_focal_loss(y_pred, y_true, alpha=0.25, gamma=2.0, reduction='mean'):
    """
    Sigmoid Focal Loss
    Args:
        y_pred: logits, shape (B, C, H, W) or (B, C)
        y_true: targets, shape (B, C, H, W) or (B, C)
        alpha: balancing factor
        gamma: focusing parameter
        reduction: 'mean', 'sum', or 'none'
    Returns:
        loss value
    """
    y_true = y_true.float()
    y_pred = y_pred.float()

    p = torch.sigmoid(y_pred)
    ce = F.binary_cross_entropy_with_logits(y_pred, y_true, reduction='none')

    p_t = y_true * p + (1 - y_true) * (1 - p)
    focal_weight = (1 - p_t) ** gamma

    if alpha is not None:
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        focal_weight = alpha_t * focal_weight

    loss = focal_weight * ce

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


def iou_loss_xywh(pred, target, reduction='mean'):
    """
    IoU Loss for bounding boxes in (cx, cy, w, h) format
    Args:
        pred: predicted boxes, shape (..., 4) as (cx, cy, w, h) in pixels
        target: target boxes, shape (..., 4) as (cx, cy, w, h) in pixels
        reduction: 'mean', 'sum', or 'none'
    Returns:
        1 - IoU
    """
    px, py, pw, ph = pred[..., 0], pred[..., 1], pred[..., 2], pred[..., 3]
    tx, ty, tw, th = target[..., 0], target[..., 1], target[..., 2], target[..., 3]

    # Convert to xyxy format
    pa_x1 = px - pw / 2
    pa_y1 = py - ph / 2
    pa_x2 = px + pw / 2
    pa_y2 = py + ph / 2

    ta_x1 = tx - tw / 2
    ta_y1 = ty - th / 2
    ta_x2 = tx + tw / 2
    ta_y2 = ty + th / 2

    # Calculate intersection
    x1 = torch.maximum(pa_x1, ta_x1)
    y1 = torch.maximum(pa_y1, ta_y1)
    x2 = torch.minimum(pa_x2, ta_x2)
    y2 = torch.minimum(pa_y2, ta_y2)

    inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)

    # Calculate areas
    area_p = torch.clamp(pw, min=0) * torch.clamp(ph, min=0)
    area_t = torch.clamp(tw, min=0) * torch.clamp(th, min=0)

    # Calculate union
    union = area_p + area_t - inter + 1e-6

    # Calculate IoU
    iou = inter / union

    loss = 1.0 - iou

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss


def bce_dice_loss(logits, y_true, reduction='mean'):
    """
    BCE + Dice Loss for segmentation
    Args:
        logits: predicted logits, shape (B, 1, H, W)
        y_true: target mask, shape (B, 1, H, W)
        reduction: 'mean' or 'sum'
    Returns:
        combined loss
    """
    y_true = y_true.float()

    # BCE loss
    bce = F.binary_cross_entropy_with_logits(logits, y_true, reduction='mean')

    # Dice loss
    probs = torch.sigmoid(logits)
    inter = (probs * y_true).sum()
    denom = probs.sum() + y_true.sum() + 1e-6
    dice = 1.0 - 2.0 * inter / denom

    return bce + dice


class CombinedLoss(nn.Module):
    """
    组合损失函数：检测损失 + 分割损失
    """
    def __init__(self, num_classes=1, patch_size=16):
        super().__init__()
        self.num_classes = num_classes
        self.patch_size = patch_size

    def forward(self, det_obj, det_cls, det_box, seg_logit,
                obj_t, cls_t, box_t, seg_mask_t, aux):
        """
        Args:
            det_obj: (B, 1, Hp, Wp)
            det_cls: (B, K, Hp, Wp)
            det_box: (B, 4, Hp, Wp)
            seg_logit: (B, 1, H', W')
            obj_t: (B, 1, Hp, Wp)
            cls_t: (B, K, Hp, Wp)
            box_t: (B, 4, Hp, Wp)
            seg_mask_t: (B, 1, H', W')
            aux: (B, 5) containing [Hp, Wp, new_h, new_w, stride]
        Returns:
            dict with individual losses and total loss
        """
        device = det_obj.device
        Hp, Wp = int(aux[0, 0].item()), int(aux[0, 1].item())
        stride = int(aux[0, 4].item())

        # Object loss
        loss_obj = sigmoid_focal_loss(det_obj, obj_t)

        # Classification loss
        loss_cls = sigmoid_focal_loss(det_cls, cls_t)

        # Box IoU loss (only for positive samples)
        pos_mask = obj_t.squeeze(1) > 0.5  # (B, Hp, Wp)

        if pos_mask.any():
            # Decode predicted boxes
            from .models import decode_boxes
            pred_abs = decode_boxes(det_box, stride, Hp, Wp, device)  # (B, 4, Hp, Wp)

            # Decode target boxes to absolute coordinates
            tx_t, ty_t, tw_t, th_t = box_t[:, 0], box_t[:, 1], box_t[:, 2], box_t[:, 3]

            grid_y = torch.arange(Hp, dtype=torch.float32, device=device).view(1, -1, 1)
            grid_x = torch.arange(Wp, dtype=torch.float32, device=device).view(1, 1, -1)
            gx = grid_x.expand(box_t.shape[0], Hp, Wp)
            gy = grid_y.expand(box_t.shape[0], Hp, Wp)

            cx_t = (tx_t + gx) * stride
            cy_t = (ty_t + gy) * stride
            w_t = tw_t * stride
            h_t = th_t * stride
            gt_abs = torch.stack([cx_t, cy_t, w_t, h_t], dim=1)  # (B, 4, Hp, Wp)

            # (B, 4, Hp, Wp) -> (B, Hp, Wp, 4)
            pred_abs_hwc = pred_abs.permute(0, 2, 3, 1)
            gt_abs_hwc = gt_abs.permute(0, 2, 3, 1)

            # Get positive samples
            pred_pos = pred_abs_hwc[pos_mask]  # (N, 4)
            gt_pos = gt_abs_hwc[pos_mask]  # (N, 4)

            loss_box = iou_loss_xywh(pred_pos, gt_pos)
        else:
            loss_box = torch.tensor(0.0, device=device)

        # Segmentation loss
        loss_seg = bce_dice_loss(seg_logit, seg_mask_t)

        # Total loss
        total_loss = loss_obj + loss_cls + loss_box + loss_seg

        return {
            'loss': total_loss,
            'loss_obj': loss_obj,
            'loss_cls': loss_cls,
            'loss_box': loss_box,
            'loss_seg': loss_seg
        }
