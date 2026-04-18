# -*- coding: utf-8 -*-
"""
infer_e2e.py
端到端推理脚本 - 直接从图像进行检测/分割推理

使用示例：
# 单张图像推理
python -m pytorch_code.infer_e2e \
  --image test.jpg \
  --weights model_e2e.pth \
  --output result.png

# 文件夹批量推理
python -m pytorch_code.infer_e2e \
  --images_dir dataset/images/val \
  --labels_dir dataset/labels/val \
  --weights model_e2e.pth \
  --save_dir runs/infer_e2e

# 使用NPZ数据集（兼容模式）
python -m pytorch_code.infer_e2e \
  --npz dataset/valid_dino_dataset.npz \
  --weights model_e2e.pth \
  --save_dir runs/infer_e2e
"""

import os
import csv
import argparse
import numpy as np
import torch
import cv2
from pathlib import Path
from tqdm import tqdm
from torchvision.ops import nms

from .models import PatchAnchorHead, decode_boxes
from .dino_backbone import DinoBackbone, DinoWithHead, preprocess_image, MODEL_DIMS
from .utils import (
    resize_rule, decode_label_bytes, scale_anns_to_resized,
    rasterize_union_mask, bbox_iou_xyxy, infer_num_classes
)

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}


def pixel_ap(prob_map, gt_bin):
    """计算像素级 AP"""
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
    """绘制边界框"""
    img = img.copy()
    for i, b in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        if labels is not None and i < len(labels):
            cv2.putText(img, labels[i], (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def vis_one(orig_img, pred_seg_prob, pred_xyxy, pred_scores,
            gt_mask=None, gt_xyxy=None, out_path=None, title_text=None):
    """生成可视化图像"""
    H, W = orig_img.shape[:2]

    # 预测热力图
    heat_pred = (np.clip(pred_seg_prob, 0, 1) * 255).astype(np.uint8)
    heat_pred = cv2.applyColorMap(heat_pred, cv2.COLORMAP_JET)
    blend_pred = cv2.addWeighted(orig_img, 0.6, heat_pred, 0.4, 0)

    # 画预测框
    labels = [f"{s:.2f}" for s in pred_scores] if len(pred_scores) > 0 else None
    blend_pred = draw_boxes(blend_pred, pred_xyxy, color=(0, 0, 255), thickness=2, labels=labels)

    if gt_mask is not None and gt_xyxy is not None:
        # 有GT时显示对比
        heat_gt = (np.clip(gt_mask, 0, 1) * 255).astype(np.uint8)
        heat_gt = cv2.applyColorMap(heat_gt, cv2.COLORMAP_JET)
        blend_gt = cv2.addWeighted(orig_img, 0.6, heat_gt, 0.4, 0)
        blend_gt = draw_boxes(blend_gt, gt_xyxy, color=(0, 255, 0), thickness=2)

        canvas = np.zeros((H, W * 2, 3), dtype=np.uint8)
        canvas[:, :W] = blend_pred
        canvas[:, W:] = blend_gt
    else:
        canvas = blend_pred

    if title_text:
        pad = 40
        out = np.zeros((canvas.shape[0] + pad, canvas.shape[1], 3), dtype=np.uint8)
        out[pad:, :] = canvas
        cv2.putText(out, title_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        out = canvas

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, out)

    return out


class EndToEndInference:
    """端到端推理类"""

    def __init__(
        self,
        weights_path,
        model_name="dinov3_vits16plus",
        dinov3_repo="/home/siton02/md0/crf/dino_gan/dinov3-main",
        weights_dir="/home/siton02/md0/crf/dino_gan/dino_model/models",
        device="cuda:0",
        conf_thr=0.25,
        nms_iou=0.5,
        max_det=300
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.conf_thr = conf_thr
        self.nms_iou = nms_iou
        self.max_det = max_det

        # 加载权重
        checkpoint = torch.load(weights_path, map_location=self.device)

        self.num_classes = checkpoint.get('num_classes', 1)
        self.in_channels = checkpoint.get('in_channels', MODEL_DIMS.get(model_name, 768))
        self.patch_size = checkpoint.get('patch_size', 16)
        saved_model_name = checkpoint.get('model_name', model_name)
        self.use_backbone = checkpoint.get('use_backbone', True)

        if saved_model_name:
            model_name = saved_model_name

        # 创建模型
        head = PatchAnchorHead(
            in_channels=self.in_channels,
            num_classes=self.num_classes,
            patch_size=self.patch_size
        )

        if self.use_backbone:
            self.model = DinoWithHead(
                head=head,
                model_name=model_name,
                dinov3_repo=dinov3_repo,
                weights_dir=weights_dir,
                freeze_backbone=True,
                device=str(self.device)
            )
            # 只加载head的权重
            self.model.head.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model = head
            self.model.load_state_dict(checkpoint['model_state_dict'])

        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"[Inference] 加载模型: {weights_path}")
        print(f"[Inference] 使用backbone: {self.use_backbone}")
        print(f"[Inference] 类别数: {self.num_classes}")
        print(f"[Inference] Patch size: {self.patch_size}")

    def predict_image(self, img_bgr, image_size=768):
        """
        对单张图像进行预测
        Args:
            img_bgr: BGR格式的图像
            image_size: 目标图像大小
        Returns:
            pred_xyxy: 预测框 (N, 4)
            pred_scores: 预测分数 (N,)
            seg_prob: 分割概率图 (H', W')
            size_info: (H0, W0, new_h, new_w, Hp, Wp)
        """
        H0, W0 = img_bgr.shape[:2]

        # 预处理图像
        x, (_, _, new_h, new_w, Hp, Wp) = preprocess_image(
            img_bgr, image_size, self.patch_size, self.device
        )

        with torch.no_grad():
            det_obj, det_cls, det_box, seg_logit = self.model(x)

            seg_prob = torch.sigmoid(seg_logit[0]).cpu().numpy()[0]
            obj = torch.sigmoid(det_obj[0]).cpu().numpy()[0]
            cls = torch.sigmoid(det_cls[0]).cpu().numpy()
            cls = cls.transpose(1, 2, 0)
            score_map = obj[..., None] * cls

            boxes_abs = decode_boxes(det_box[0], self.patch_size, Hp, Wp, self.device)
            boxes_abs = boxes_abs.cpu().numpy()

            Hp_, Wp_, K = score_map.shape
            scores = score_map.reshape(-1)
            order = np.argsort(-scores)
            ys, xs, ks = np.unravel_index(order, (Hp_, Wp_, K))
            keep = scores[order] > self.conf_thr
            ys, xs, ks = ys[keep], xs[keep], ks[keep]
            sel_scores = scores[order][keep]

            if ys.size > 0:
                boxes_abs_hwc = boxes_abs.transpose(1, 2, 0)
                cxcywh = boxes_abs_hwc[ys, xs, :]

                xyxy = np.zeros_like(cxcywh)
                xyxy[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] / 2
                xyxy[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] / 2
                xyxy[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] / 2
                xyxy[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] / 2

                boxes_tensor = torch.from_numpy(xyxy).float()
                scores_tensor = torch.from_numpy(sel_scores).float()
                sel = nms(boxes_tensor, scores_tensor, self.nms_iou)
                sel = sel[:self.max_det].numpy()

                pred_xyxy = xyxy[sel]
                pred_scores = sel_scores[sel]
            else:
                pred_xyxy = np.zeros((0, 4), dtype=np.float32)
                pred_scores = np.zeros((0,), dtype=np.float32)

        size_info = (H0, W0, new_h, new_w, Hp, Wp)
        return pred_xyxy, pred_scores, seg_prob, size_info


def run_infer_folder(
    inferencer,
    images_dir,
    labels_dir=None,
    image_size=768,
    save_dir="runs/infer_e2e",
    limit=-1
):
    """对文件夹进行批量推理"""
    images_dir = Path(images_dir)
    if labels_dir:
        labels_dir = Path(labels_dir)

    # 获取所有图像
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(images_dir.glob(f"*{ext}"))
        image_files.extend(images_dir.glob(f"*{ext.upper()}"))
    image_files = sorted(list(set(image_files)))

    if limit > 0:
        image_files = image_files[:limit]

    print(f"[Inference] 找到 {len(image_files)} 张图像")

    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "summary.csv")

    seg_ious, seg_aps = [], []
    det_all_scores, det_all_matches = [], []
    det_tp_ious = []
    num_gt_all = 0
    has_labels = labels_dir is not None

    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        if has_labels:
            writer.writerow(["key", "seg_IoU", "seg_pixelAP", "num_pred", "num_gt", "TP@0.5", "mean_IoU_TP"])
        else:
            writer.writerow(["key", "num_pred"])

        pbar = tqdm(image_files, desc="Inference")
        for image_path in pbar:
            key = image_path.stem

            # 读取图像
            img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                print(f"[Warning] 无法读取: {image_path}")
                continue

            H0, W0 = img_bgr.shape[:2]

            # 推理
            pred_xyxy, pred_scores, seg_prob, size_info = inferencer.predict_image(img_bgr, image_size)
            _, _, new_h, new_w, Hp, Wp = size_info

            img_resized = cv2.resize(img_bgr, (new_w, new_h))

            # 加载GT（如果有）
            gt_mask = None
            gt_boxes = None
            seg_iou = 0.0
            ap_pix = 0.0
            num_gt = 0
            tp_cnt = 0
            mean_iou_tp = 0.0

            if has_labels:
                label_path = labels_dir / (key + ".txt")
                if label_path.exists():
                    with open(label_path, 'r') as f:
                        label_bytes = f.read().encode('utf-8')

                    from .utils import decode_label_bytes, scale_anns_to_resized, rasterize_union_mask
                    jd0 = decode_label_bytes(label_bytes, H0, W0)
                    jd = scale_anns_to_resized(jd0, new_h, new_w, H0, W0)

                    gt_mask = rasterize_union_mask(new_h, new_w, jd["anns"]).astype(np.float32)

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

                    gt_boxes = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 4))

                    # 计算指标
                    seg_bin = (seg_prob >= 0.5).astype(np.uint8)
                    gt_bin = gt_mask.astype(np.uint8)
                    inter = (seg_bin & gt_bin).sum()
                    union = (seg_bin | gt_bin).sum() + 1e-6
                    seg_iou = float(inter / union)
                    ap_pix = pixel_ap(seg_prob, gt_bin) or 0.0

                    num_gt = len(gt_boxes)
                    num_gt_all += num_gt

                    if len(pred_xyxy) > 0 and num_gt > 0:
                        ious = bbox_iou_xyxy(pred_xyxy.astype(np.float32), gt_boxes.astype(np.float32))
                        taken = set()
                        iou_tp_list = []
                        for i in range(len(pred_scores)):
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

                    seg_ious.append(seg_iou)
                    if ap_pix:
                        seg_aps.append(ap_pix)

            # 可视化
            num_pred = len(pred_xyxy)
            if has_labels and gt_mask is not None:
                title = f"{key} | IoU={seg_iou:.3f}, AP={ap_pix:.3f}, pred={num_pred}, gt={num_gt}, TP={tp_cnt}"
            else:
                title = f"{key} | pred={num_pred}"

            out_path = os.path.join(save_dir, f"vis_{key}.png")
            vis_one(img_resized, seg_prob, pred_xyxy, pred_scores,
                    gt_mask, gt_boxes, out_path, title_text=title)

            # CSV行
            if has_labels:
                writer.writerow([key, f"{seg_iou:.6f}", f"{ap_pix:.6f}",
                                 num_pred, num_gt, tp_cnt, f"{mean_iou_tp:.6f}"])
            else:
                writer.writerow([key, num_pred])

            if has_labels and seg_ious:
                pbar.set_postfix(segIoU=np.mean(seg_ious),
                                 pixAP=np.mean(seg_aps) if seg_aps else 0.0)

    # 汇总
    if has_labels and seg_ious:
        seg_miou = float(np.mean(seg_ious))
        seg_map_pix = float(np.mean(seg_aps)) if seg_aps else 0.0

        if det_all_scores:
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
            det_map50 = sum((rec_points[i + 1] - rec_points[i]) * prec_points[i + 1]
                            for i in range(len(rec_points) - 1))
        else:
            det_map50 = 0.0

        det_mean_iou_tp = float(np.mean(det_tp_ious)) if det_tp_ious else 0.0

        with open(csv_path, "a", newline="") as fcsv:
            writer = csv.writer(fcsv)
            writer.writerow([])
            writer.writerow(["[SUMMARY] seg_mIoU", f"{seg_miou:.6f}"])
            writer.writerow(["[SUMMARY] seg_mAP(pixels)", f"{seg_map_pix:.6f}"])
            writer.writerow(["[SUMMARY] det_mAP@0.5", f"{det_map50:.6f}"])
            writer.writerow(["[SUMMARY] det_mean_IoU(TP)", f"{det_mean_iou_tp:.6f}"])

        print("\n========== 汇总 ==========")
        print(f"Seg mIoU            : {seg_miou:.4f}")
        print(f"Seg mAP (pixels)    : {seg_map_pix:.4f}")
        print(f"Det mAP@0.5         : {det_map50:.4f}")
        print(f"Det mean IoU (TP)   : {det_mean_iou_tp:.4f}")

    print(f"结果已保存到: {save_dir}")


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # 输入选项
    input_group = parser.add_argument_group('Input')
    input_group.add_argument("--image", type=str, default=None, help="单张图像路径")
    input_group.add_argument("--images_dir", type=str, default=None, help="图像文件夹路径")
    input_group.add_argument("--labels_dir", type=str, default=None, help="标注文件夹路径（可选）")
    input_group.add_argument("--npz", type=str, default=None, help="NPZ数据集路径（兼容模式）")

    # 模型选项
    model_group = parser.add_argument_group('Model')
    model_group.add_argument("--weights", required=True, help="模型权重路径")
    model_group.add_argument("--model_name", type=str, default="dinov3_vits16plus")
    model_group.add_argument("--dinov3_repo", type=str,
                             default="/home/siton02/md0/crf/dino_gan/dinov3-main")
    model_group.add_argument("--weights_dir", type=str,
                             default="/home/siton02/md0/crf/dino_gan/dino_model/models")

    # 推理选项
    infer_group = parser.add_argument_group('Inference')
    infer_group.add_argument("--image_size", type=int, default=768)
    infer_group.add_argument("--conf_thr", type=float, default=0.25)
    infer_group.add_argument("--nms_iou", type=float, default=0.5)
    infer_group.add_argument("--max_det", type=int, default=300)
    infer_group.add_argument("--device", type=str, default="cuda:0")

    # 输出选项
    output_group = parser.add_argument_group('Output')
    output_group.add_argument("--output", type=str, default=None, help="单张图像输出路径")
    output_group.add_argument("--save_dir", type=str, default="runs/infer_e2e")
    output_group.add_argument("--limit", type=int, default=-1, help="限制处理数量")

    args = parser.parse_args()

    # 创建推理器
    inferencer = EndToEndInference(
        weights_path=args.weights,
        model_name=args.model_name,
        dinov3_repo=args.dinov3_repo,
        weights_dir=args.weights_dir,
        device=args.device,
        conf_thr=args.conf_thr,
        nms_iou=args.nms_iou,
        max_det=args.max_det
    )

    if args.image:
        # 单张图像推理
        img_bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"无法读取图像: {args.image}")

        pred_xyxy, pred_scores, seg_prob, size_info = inferencer.predict_image(img_bgr, args.image_size)
        _, _, new_h, new_w, _, _ = size_info

        img_resized = cv2.resize(img_bgr, (new_w, new_h))

        out_path = args.output or "result.png"
        title = f"pred={len(pred_xyxy)}"
        vis_one(img_resized, seg_prob, pred_xyxy, pred_scores,
                out_path=out_path, title_text=title)

        print(f"[Info] 检测到 {len(pred_xyxy)} 个目标")
        print(f"[Info] 结果保存到: {out_path}")

    elif args.images_dir:
        # 文件夹批量推理
        run_infer_folder(
            inferencer=inferencer,
            images_dir=args.images_dir,
            labels_dir=args.labels_dir,
            image_size=args.image_size,
            save_dir=args.save_dir,
            limit=args.limit if args.limit > 0 else -1
        )

    elif args.npz:
        # NPZ兼容模式（使用原来的infer.py逻辑）
        from .infer import run_infer
        run_infer(
            npz_path=args.npz,
            weights=args.weights,
            image_size=args.image_size,
            patch_size=inferencer.patch_size,
            num_classes=inferencer.num_classes,
            conf_thr=args.conf_thr,
            nms_iou=args.nms_iou,
            max_det=args.max_det,
            limit=args.limit if args.limit > 0 else -1,
            save_dir=args.save_dir,
            device=args.device
        )

    else:
        print("请指定 --image, --images_dir 或 --npz")


if __name__ == "__main__":
    main()
