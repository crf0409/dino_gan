# -*- coding: utf-8 -*-
"""
infer.py
PyTorch版本的推理和可视化脚本

使用示例：
python -m pytorch_code.infer \
  --npz /home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/valid_dino_dataset.npz \
  --weights patch_head_pytorch.pth \
  --image_size 768 \
  --patch_size 16 \
  --conf_thr 0.25 \
  --nms_iou 0.5 \
  --max_det 300 \
  --limit -1 \
  --save_dir runs/infer_vis_pytorch
"""

import os
import csv
import argparse
import numpy as np
import torch
import cv2
from tqdm import tqdm
from torchvision.ops import nms

from .models import PatchAnchorHead, decode_boxes
from .utils import (
    resize_rule, decode_label_bytes, scale_anns_to_resized,
    rasterize_union_mask, bbox_iou_xyxy, infer_num_classes
)


def pixel_ap(prob_map, gt_bin):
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


def draw_boxes(img, boxes_xyxy, color=(0, 0, 255), thickness=2, labels=None):
    """在图像上绘制边界框"""
    img = img.copy()
    for i, b in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        if labels is not None and i < len(labels):
            cv2.putText(img, labels[i], (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def vis_one(orig_img_resized, pred_seg_prob, pred_xyxy, pred_scores,
            gt_mask, gt_xyxy, out_path, title_text=None):
    """生成单张可视化图像"""
    H, W, _ = orig_img_resized.shape

    # 预测热力图
    heat_pred = (np.clip(pred_seg_prob, 0, 1) * 255).astype(np.uint8)
    heat_pred = cv2.applyColorMap(heat_pred, cv2.COLORMAP_JET)

    # GT 热力图
    heat_gt = (np.clip(gt_mask, 0, 1) * 255).astype(np.uint8)
    heat_gt = cv2.applyColorMap(heat_gt, cv2.COLORMAP_JET)

    # 热力图覆盖在原始图片上
    blend_pred = cv2.addWeighted(orig_img_resized, 0.6, heat_pred, 0.4, 0)
    blend_gt = cv2.addWeighted(orig_img_resized, 0.6, heat_gt, 0.4, 0)

    # 画框
    labels = [f"{s:.2f}" for s in pred_scores] if len(pred_scores) > 0 else None
    blend_pred = draw_boxes(blend_pred, pred_xyxy, color=(0, 0, 255), thickness=2, labels=labels)
    blend_gt = draw_boxes(blend_gt, gt_xyxy, color=(0, 255, 0), thickness=2)

    # 拼图
    canvas = np.zeros((H, W * 2, 3), dtype=np.uint8)
    canvas[:, :W] = blend_pred
    canvas[:, W:] = blend_gt

    if title_text:
        pad = 40
        out = np.zeros((H + pad, W * 2, 3), dtype=np.uint8)
        out[pad:, :] = canvas
        cv2.putText(out, title_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        out = canvas

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, out)


def run_infer(npz_path, weights, image_size=768, patch_size=16,
              num_classes=-1, conf_thr=0.25, nms_iou=0.5, max_det=300,
              limit=-1, save_dir="runs/infer_vis_pytorch", device="cuda:0"):
    """运行推理和可视化"""

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[Info] Using device: {device}")

    # 读取数据
    data = np.load(npz_path, allow_pickle=False)
    keys = sorted([k[:-9] for k in data.files if k.endswith("_features")])
    if limit is not None and limit > 0:
        keys = keys[:limit]

    # 自动推断类别数
    if num_classes is None or num_classes <= 0:
        num_classes = infer_num_classes(npz_path)
        print(f"[Info] 自动推断 num_classes = {num_classes}")

    # 加载模型
    checkpoint = torch.load(weights, map_location=device)

    if 'model_state_dict' in checkpoint:
        in_channels = checkpoint.get('in_channels', 768)
        saved_num_classes = checkpoint.get('num_classes', num_classes)
        saved_patch_size = checkpoint.get('patch_size', patch_size)

        model = PatchAnchorHead(
            in_channels=in_channels,
            num_classes=saved_num_classes,
            patch_size=saved_patch_size
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[Info] 加载模型权重: {weights} (epoch={checkpoint.get('epoch', 'N/A')})")
    else:
        # 假设是直接保存的state_dict
        k0 = keys[0]
        sample_feats = data[f"{k0}_features"]
        in_channels = sample_feats.shape[-1]

        model = PatchAnchorHead(
            in_channels=in_channels,
            num_classes=num_classes,
            patch_size=patch_size
        )
        model.load_state_dict(checkpoint)
        print(f"[Info] 加载模型权重: {weights}")

    model = model.to(device)
    model.eval()

    # 评估统计
    seg_ious, seg_aps = [], []
    det_all_scores, det_all_matches = [], []
    det_tp_ious = []
    num_gt_all = 0

    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "summary.csv")

    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["key", "seg_IoU", "seg_pixelAP", "num_pred", "num_gt", "TP@0.5", "mean_IoU_TP"])

        pbar = tqdm(keys, desc="Infer & Visualize")
        for key in pbar:
            feats = data[f"{key}_features"]
            H0, W0, _ = data[f"{key}_image_hw"]
            label_bytes = data[f"{key}_label_bytes"]

            # 读取原始图像
            jpg_bytes = data[f'{key}_image_jpeg']
            orig_img = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

            new_h, new_w, Hp, Wp = resize_rule(H0, W0, image_size, patch_size)
            orig_img_resized = cv2.resize(orig_img, (new_w, new_h))

            C = feats.shape[-1]
            feats2d = feats.reshape(Hp, Wp, C).astype(np.float32)

            # 解析 GT
            jd0 = decode_label_bytes(label_bytes, H0, W0)
            jd = scale_anns_to_resized(jd0, new_h, new_w, H0, W0)
            gt_mask = rasterize_union_mask(new_h, new_w, jd["anns"]).astype(np.uint8)

            gt_boxes = []
            for a in jd["anns"]:
                if "bbox" in a and a["bbox"] is not None:
                    x, y, w, h = a["bbox"]
                    gt_boxes.append([x, y, x + w, y + h])
                elif "segmentation" in a and a["segmentation"]:
                    xs = a["segmentation"][0][0::2]
                    ys = a["segmentation"][0][1::2]
                    x1, x2 = min(xs), max(xs)
                    y1, y2 = min(ys), max(ys)
                    gt_boxes.append([x1, y1, x2, y2])

            gt_boxes = np.array(gt_boxes, dtype=np.float32) if len(gt_boxes) > 0 else np.zeros((0, 4), dtype=np.float32)

            # 推理
            with torch.no_grad():
                feats_tensor = torch.from_numpy(feats2d).permute(2, 0, 1).unsqueeze(0).to(device)
                det_obj, det_cls, det_box, seg_logit = model(feats_tensor)

                seg_prob = torch.sigmoid(seg_logit[0]).cpu().numpy()[0]  # (H', W')

                obj = torch.sigmoid(det_obj[0]).cpu().numpy()[0]  # (Hp, Wp)
                cls = torch.sigmoid(det_cls[0]).cpu().numpy()  # (K, Hp, Wp)
                cls = cls.transpose(1, 2, 0)  # (Hp, Wp, K)
                score_map = obj[..., None] * cls

                # 取分数并过滤
                Hp_, Wp_, K = score_map.shape
                scores = score_map.reshape(-1)
                order = np.argsort(-scores)
                ys, xs, ks = np.unravel_index(order, (Hp_, Wp_, K))
                keep = scores[order] > conf_thr
                ys, xs, ks = ys[keep], xs[keep], ks[keep]
                sel_scores = scores[order][keep]

                # 解码到像素坐标
                boxes_abs = decode_boxes(det_box[0], patch_size, Hp, Wp, device)
                boxes_abs = boxes_abs.cpu().numpy()  # (4, Hp, Wp)
                boxes_abs_hwc = boxes_abs.transpose(1, 2, 0)  # (Hp, Wp, 4)

                if ys.size > 0:
                    cxcywh = boxes_abs_hwc[ys, xs, :]
                    xyxy = np.zeros_like(cxcywh)
                    xyxy[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] / 2
                    xyxy[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] / 2
                    xyxy[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] / 2
                    xyxy[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] / 2

                    # NMS
                    boxes_tensor = torch.from_numpy(xyxy).float()
                    scores_tensor = torch.from_numpy(sel_scores).float()
                    sel = nms(boxes_tensor, scores_tensor, nms_iou)
                    sel = sel[:max_det].numpy()
                    pred_xyxy = xyxy[sel]
                    pred_scores = sel_scores[sel]
                else:
                    pred_xyxy = np.zeros((0, 4), dtype=np.float32)
                    pred_scores = np.zeros((0,), dtype=np.float32)

            # 计算单图指标
            seg_bin = (seg_prob >= 0.5).astype(np.uint8)
            inter = (seg_bin & gt_mask).sum()
            union = (seg_bin | gt_mask).sum() + 1e-6
            seg_iou = float(inter / union)
            ap_pix = pixel_ap(seg_prob, gt_mask)
            if ap_pix is None:
                ap_pix = 0.0

            num_gt = len(gt_boxes)
            num_pred = len(pred_xyxy)
            tp_cnt = 0
            mean_iou_tp = 0.0

            if num_pred > 0 and num_gt > 0:
                ious = bbox_iou_xyxy(pred_xyxy.astype(np.float32), gt_boxes.astype(np.float32))
                taken = set()
                iou_tp_list = []
                for i in range(num_pred):
                    j = int(np.argmax(ious[i]))
                    iou = float(ious[i, j])
                    det_all_scores.append(float(pred_scores[i]))
                    if iou >= 0.5 and j not in taken:
                        det_all_matches.append(1)
                        iou_tp_list.append(iou)
                        taken.add(j)
                    else:
                        det_all_matches.append(0)
                tp_cnt = len(iou_tp_list)
                if tp_cnt > 0:
                    mean_iou_tp = float(np.mean(iou_tp_list))
                    det_tp_ious.extend(iou_tp_list)
            else:
                for s in pred_scores:
                    det_all_scores.append(float(s))
                    det_all_matches.append(0)

            num_gt_all += num_gt

            # 可视化
            title = (f"{key} | segIoU={seg_iou:.3f}, pixAP={ap_pix:.3f}, "
                     f"pred={num_pred}, gt={num_gt}, TP@0.5={tp_cnt}, mIoU(TP)={mean_iou_tp:.3f}")
            out_path = os.path.join(save_dir, f"vis_{key}.png")
            vis_one(orig_img_resized, seg_prob, pred_xyxy, pred_scores,
                    gt_mask, gt_boxes, out_path, title_text=title)

            # CSV 行
            writer.writerow([key, f"{seg_iou:.6f}", f"{ap_pix:.6f}",
                             num_pred, num_gt, tp_cnt, f"{mean_iou_tp:.6f}"])

            seg_ious.append(seg_iou)
            if ap_pix is not None:
                seg_aps.append(ap_pix)
            pbar.set_postfix(segIoU=np.mean(seg_ious),
                             pixAP=np.mean(seg_aps) if len(seg_aps) > 0 else 0.0)

    # 汇总检测 mAP@0.5
    if len(det_all_scores) == 0 or num_gt_all == 0:
        det_map50 = 0.0
    else:
        order = np.argsort(-np.asarray(det_all_scores))
        tp = np.asarray(det_all_matches)[order].astype(np.float32)
        fp = 1.0 - tp
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall = tp_cum / max(1, num_gt_all)
        precision = tp_cum / np.maximum(1, tp_cum + fp_cum)
        for i in range(len(precision) - 2, -1, -1):
            precision[i] = max(precision[i], precision[i + 1])
        rec_points = np.concatenate(([0.0], recall, [1.0]))
        prec_points = np.concatenate(([1.0], precision, [0.0]))
        det_map50 = 0.0
        for i in range(len(rec_points) - 1):
            det_map50 += (rec_points[i + 1] - rec_points[i]) * prec_points[i + 1]
        det_map50 = float(det_map50)

    seg_miou = float(np.mean(seg_ious)) if len(seg_ious) > 0 else 0.0
    seg_map_pix = float(np.mean(seg_aps)) if len(seg_aps) > 0 else 0.0
    det_mean_iou_tp = float(np.mean(det_tp_ious)) if len(det_tp_ious) > 0 else 0.0

    # 追加写入汇总到 CSV 末尾
    with open(csv_path, "a", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([])
        writer.writerow(["[SUMMARY] seg_mIoU", seg_miou])
        writer.writerow(["[SUMMARY] seg_mAP(pixels)", seg_map_pix])
        writer.writerow(["[SUMMARY] det_mAP@0.5", det_map50])
        writer.writerow(["[SUMMARY] det_mean_IoU(TP)", det_mean_iou_tp])

    print("\n========== 汇总 ==========")
    print(f"Seg mIoU            : {seg_miou:.4f}")
    print(f"Seg mAP (pixels)    : {seg_map_pix:.4f}")
    print(f"Det mAP@0.5         : {det_map50:.4f}")
    print(f"Det mean IoU (TP)   : {det_mean_iou_tp:.4f}")
    print(f"可视化图片与 CSV 已保存到: {save_dir}")


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--npz", required=True, help="测试/验证集 *_dino_dataset.npz 路径")
    parser.add_argument("--weights", default="patch_head_pytorch.pth",
                        help="训练保存的权重文件路径(.pth)")
    parser.add_argument("--image_size", type=int, default=768)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--num_classes", type=int, default=-1, help="<=0 时自动推断")
    parser.add_argument("--conf_thr", type=float, default=0.25)
    parser.add_argument("--nms_iou", type=float, default=0.50)
    parser.add_argument("--max_det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=-1, help="只可视化前 N 张，<=0 表示全部")
    parser.add_argument("--save_dir", type=str, default="runs/infer_vis_pytorch")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    run_infer(
        npz_path=args.npz,
        weights=args.weights,
        image_size=args.image_size,
        patch_size=args.patch_size,
        num_classes=args.num_classes,
        conf_thr=args.conf_thr,
        nms_iou=args.nms_iou,
        max_det=args.max_det,
        limit=(args.limit if args.limit and args.limit > 0 else -1),
        save_dir=args.save_dir,
        device=args.device
    )


if __name__ == "__main__":
    main()
