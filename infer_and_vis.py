# -*- coding: utf-8 -*-
"""
infer_and_vis.py

读取训练阶段导出的 DINO 特征数据集(*_dino_dataset.npz)，
加载 patch-head 训练得到的权重，执行推理，并将推理效果可视化保存为图片。


可视化内容：
- 左侧：原始图片 + 预测分割热力图 + 预测检测框(红)。
- 右侧：原始图片 + GT 分割热力图 + GT 检测框(绿)。
- 每张图标题处给出该样本的简单评估指标（mIoU、pixel-AP、#pred/#gt、TP@0.5）。
- 同时生成一个 CSV 汇总文件，记录每个样本及整体汇总的指标。

使用示例：
python infer_and_vis.py \
  --npz /home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/valid_dino_dataset.npz \
  --weights patch_head_tf.keras \
  --image_size 768 \
  --patch_size 16 \
  --conf_thr 0.25 \
  --nms_iou 0.5 \
  --max_det 300 \
  --limit -1 \
  --save_dir runs/infer_vis_overlay
"""

import os, io, json, math, argparse, csv
import numpy as np
import tensorflow as tf
import cv2
from tqdm import tqdm

# ----------------------------- 基础工具（与训练保持一致） -----------------------------

def resize_rule(H0, W0, image_size, patch_size):
    new_h = int(image_size)
    new_w = int(W0 * new_h / H0)
    new_w = (new_w // patch_size) * patch_size
    Hp = new_h // patch_size
    Wp = new_w // patch_size
    return new_h, new_w, Hp, Wp

def decode_label_bytes(label_bytes, H0, W0):
    if label_bytes is None or len(label_bytes) == 0:
        return {"width": W0, "height": H0, "anns": []}
    raw = label_bytes.tobytes() if isinstance(label_bytes, np.ndarray) else label_bytes
    txt = raw.decode("utf-8", "replace").strip()

    # JSON （COCO 风格）
    try:
        jd = json.loads(txt)
        if "width" not in jd:  jd["width"]  = W0
        if "height" not in jd: jd["height"] = H0
        if "anns" not in jd:   jd["anns"]   = []
        return jd
    except Exception:
        pass

    # YOLO 文本
    anns = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if not parts: continue
        try:
            cls = int(float(parts[0])); vals = [float(x) for x in parts[1:]]
        except Exception:
            continue
        bbox = None; poly = None
        if len(vals) == 4:
            cx, cy, w, h = vals
            x1 = (cx - w/2.0) * W0; y1 = (cy - h/2.0) * H0
            bbox = [max(0.0, x1), max(0.0, y1), max(1.0, w*W0), max(1.0, h*H0)]
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs = vals[0::2]; ys = vals[1::2]
            poly = []
            for x, y in zip(xs, ys):
                poly += [float(np.clip(x*W0, 0, W0-1)), float(np.clip(y*H0, 0, H0-1))]
            xs2 = poly[0::2]; ys2 = poly[1::2]
            x_min, x_max = min(xs2), max(xs2); y_min, y_max = min(ys2), max(ys2)
            bbox = [x_min, y_min, max(1.0, x_max-x_min), max(1.0, y_max-y_min)]
        elif len(vals) >= 9 and ((len(vals)-4) % 2 == 0):
            cx, cy, w, h = vals[:4]
            x1 = (cx - w/2.0) * W0; y1 = (cy - h/2.0) * H0
            bbox = [max(0.0, x1), max(0.0, y1), max(1.0, w*W0), max(1.0, h*H0)]
            xs = vals[4::2]; ys = vals[5::2]
            poly = []
            for x, y in zip(xs, ys):
                poly += [float(np.clip(x*W0, 0, W0-1)), float(np.clip(y*H0, 0, H0-1))]
        anns.append({"category_id": int(cls), **({"bbox": bbox} if bbox else {}), **({"segmentation":[poly]} if poly else {})})
    return {"width": W0, "height": H0, "anns": anns}

def scale_anns_to_resized(jd, new_h, new_w, H0, W0):
    sx = new_w / float(W0); sy = new_h / float(H0)
    out = []
    for a in jd.get("anns", []):
        b = dict(a)
        if "bbox" in a and a["bbox"] is not None:
            x,y,w,h = a["bbox"]
            b["bbox"] = [x*sx, y*sy, w*sx, h*sy]
        if "segmentation" in a and a["segmentation"]:
            new_segs = []
            for poly in a["segmentation"]:
                p = []
                for i in range(0, len(poly), 2):
                    p += [poly[i]*sx, poly[i+1]*sy]
                new_segs.append(p)
            b["segmentation"] = new_segs
        out.append(b)
    return {"width": int(new_w), "height": int(new_h), "anns": out}

def rasterize_union_mask(new_h, new_w, anns):
    mask = np.zeros((new_h, new_w), dtype=np.uint8)
    polys = []
    for a in anns:
        segs = a.get("segmentation")
        if not segs: continue
        for poly in segs:
            pts = np.array(poly, dtype=np.float32).reshape(-1,2)
            polys.append(pts.astype(np.int32))
    if polys:
        cv2.fillPoly(mask, polys, 1)
    return mask

def bbox_iou_xyxy(a, b):
    N, M = a.shape[0], b.shape[0]
    ious = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        ax1,ay1,ax2,ay2 = a[i]
        aarea = max(0, ax2-ax1) * max(0, ay2-ay1)
        for j in range(M):
            bx1,by1,bx2,by2 = b[j]
            w = max(0.0, min(ax2,bx2)-max(ax1,bx1))
            h = max(0.0, min(ay2,by2)-max(ay1,by1))
            inter = w*h
            barea = max(0, bx2-bx1) * max(0, by2-by1)
            union = aarea + barea - inter + 1e-6
            ious[i,j] = inter/union
    return ious

def infer_num_classes(npz_path):
    data = np.load(npz_path, allow_pickle=False)
    keys = [k[:-9] for k in data.files if k.endswith("_features")]
    max_cid = 0
    for key in keys:
        H0, W0, _ = data[f"{key}_image_hw"]
        lbs = data[f"{key}_label_bytes"]
        jd = decode_label_bytes(lbs, H0, W0)
        for a in jd.get("anns", []):
            max_cid = max(max_cid, int(a.get("category_id", 0)))
    return max_cid + 1

# ----------------------------- 模型（Head，与训练一致） -----------------------------

class PatchAnchorHead(tf.keras.Model):
    def __init__(self, num_classes=1, patch_size=16, seg_ups=4, ch=256, **kw):
        super().__init__(**kw)
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.stem = tf.keras.Sequential([
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu")
        ])
        self.head_det = tf.keras.Sequential([
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
        ])
        self.det_obj = tf.keras.layers.Conv2D(1, 1, padding="same", activation=None, name="det_obj")
        self.det_cls = tf.keras.layers.Conv2D(self.num_classes, 1, padding="same", activation=None, name="det_cls")
        self.det_box = tf.keras.layers.Conv2D(4, 1, padding="same", activation=None, name="det_box")

        self.head_seg = tf.keras.Sequential([
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2DTranspose(ch//2, 4, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(ch//2, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2DTranspose(ch//4, 4, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(ch//4, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2DTranspose(ch//8, 4, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(ch//8, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2DTranspose(ch//8, 4, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(1, 1, padding="same", activation=None, name="seg_logit")
        ])

    def call(self, x, training=False):
        s = self.stem(x)
        d = self.head_det(s)
        det_obj = self.det_obj(d)
        det_cls = self.det_cls(d)
        det_box = self.det_box(d)
        seg_logit = self.head_seg(s)
        return det_obj, det_cls, det_box, seg_logit

# ----------------------------- 推理/可视化 -----------------------------

def decode_boxes(det_box, stride, Hp, Wp):
    tx,ty,tw,th = tf.unstack(det_box, axis=-1)
    grid_y = tf.reshape(tf.range(Hp, dtype=tf.float32), (-1,1))
    grid_x = tf.reshape(tf.range(Wp, dtype=tf.float32), (1,-1))
    gx = tf.tile(grid_x, [Hp,1]); gy = tf.tile(grid_y, [1,Wp])
    cx = (tf.sigmoid(tx) + gx) * stride
    cy = (tf.sigmoid(ty) + gy) * stride
    w = tf.maximum(0.1, tf.nn.softplus(tw)) * stride
    h = tf.maximum(0.1, tf.nn.softplus(th)) * stride
    return tf.stack([cx, cy, w, h], axis=-1)

def pixel_ap(prob_map, gt_bin):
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
        if mpre[i] < mpre[i+1]:
            mpre[i] = mpre[i+1]
    ap = np.sum((mrec[1:] - mrec[:-1]) * mpre[1:])
    return float(ap)

def draw_boxes(img, boxes_xyxy, color=(0,0,255), thickness=2, labels=None):
    img = img.copy()
    for i, b in enumerate(boxes_xyxy):
        x1,y1,x2,y2 = [int(round(v)) for v in b]
        cv2.rectangle(img, (x1,y1), (x2,y2), color, thickness)
        if labels is not None and i < len(labels):
            cv2.putText(img, labels[i], (x1, max(0, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img

# --- MODIFIED FUNCTION ---
def vis_one(orig_img_resized, pred_seg_prob, pred_xyxy, pred_scores, gt_mask, gt_xyxy, out_path, title_text=None):
    H, W, _ = orig_img_resized.shape
    # 预测热力图
    heat_pred = (np.clip(pred_seg_prob, 0, 1) * 255).astype(np.uint8)
    heat_pred = cv2.applyColorMap(heat_pred, cv2.COLORMAP_JET)
    # GT 热力图
    heat_gt = (np.clip(gt_mask, 0, 1) * 255).astype(np.uint8)
    heat_gt = cv2.applyColorMap(heat_gt, cv2.COLORMAP_JET)

    # 【修改点】将热力图覆盖在原始图片上，而不是黑背景
    blend_pred = cv2.addWeighted(orig_img_resized, 0.6, heat_pred, 0.4, 0)
    blend_gt   = cv2.addWeighted(orig_img_resized, 0.6, heat_gt,   0.4, 0)

    # 画框
    labels = [f"{s:.2f}" for s in pred_scores] if len(pred_scores)>0 else None
    blend_pred = draw_boxes(blend_pred, pred_xyxy, color=(0,0,255), thickness=2, labels=labels)  # 红：预测
    blend_gt   = draw_boxes(blend_gt,   gt_xyxy,   color=(0,255,0), thickness=2)                 # 绿：GT

    # 拼图
    canvas = np.zeros((H, W*2, 3), dtype=np.uint8)
    canvas[:, :W] = blend_pred
    canvas[:, W:] = blend_gt

    if title_text:
        # 在顶端加标题条
        pad = 40
        out = np.zeros((H+pad, W*2, 3), dtype=np.uint8)
        out[pad:, :] = canvas
        cv2.putText(out, title_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 2, cv2.LINE_AA)
    else:
        out = canvas

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, out)

def run_infer(npz_path, weights, image_size=768, patch_size=16,
              num_classes=-1, conf_thr=0.25, nms_iou=0.5, max_det=300,
              limit=-1, save_dir="runs/infer_vis"):

    # 读取数据
    data = np.load(npz_path, allow_pickle=False)
    keys = sorted([k[:-9] for k in data.files if k.endswith("_features")])
    if limit is not None and limit > 0:
        keys = keys[:limit]

    # 自动推断类别数
    if num_classes is None or num_classes <= 0:
        num_classes = infer_num_classes(npz_path)
        print(f"[Info] 自动推断 num_classes = {num_classes}")

    # 取第一张样本的 Hp/Wp/C 以便建图
    k0 = keys[0]
    H0, W0, _ = data[f"{k0}_image_hw"]
    new_h, new_w, Hp0, Wp0 = resize_rule(H0, W0, image_size, patch_size)
    feats0 = data[f"{k0}_features"].reshape(Hp0, Wp0, -1).astype(np.float32)
    C = feats0.shape[-1]

    # 构建并加载模型
    ext = os.path.splitext(weights)[1].lower()
    is_dir = os.path.isdir(weights)
    try:
        if is_dir or ext in [".keras", ".h5"]:
            model = tf.keras.models.load_model(
                weights,
                compile=False,
                custom_objects={"PatchAnchorHead": PatchAnchorHead}
            )
            print(f"[Info] 以完整 Keras 模型方式加载: {weights}")
        else:
            model = PatchAnchorHead(num_classes=num_classes, patch_size=patch_size)
            _ = model(tf.zeros((1, Hp0, Wp0, C), dtype=tf.float32), training=False)
            model.load_weights(weights).expect_partial()
            print(f"[Info] 以仅权重方式加载: {weights}")
    except Exception as e:
        raise RuntimeError(f"加载模型/权重失败: {weights}\n{e}")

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

            # --- NEW ---
            # 【修改点】从 NPZ 读取原始 JPG 图像字节并解码
            jpg_bytes = data[f'{key}_image_jpeg']
            orig_img = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

            new_h, new_w, Hp, Wp = resize_rule(H0, W0, image_size, patch_size)

            # 【修改点】将原始图像缩放到与推理输出相同的尺寸，以便叠加
            # 注意 cv2.resize 的尺寸参数是 (W, H)
            orig_img_resized = cv2.resize(orig_img, (new_w, new_h))

            C = feats.shape[-1]
            feats2d = feats.reshape(Hp, Wp, C).astype(np.float32)

            # 解析 GT
            jd0  = decode_label_bytes(label_bytes, H0, W0)
            jd   = scale_anns_to_resized(jd0, new_h, new_w, H0, W0)
            gt_mask = rasterize_union_mask(new_h, new_w, jd["anns"]).astype(np.uint8)
            gt_boxes = []
            for a in jd["anns"]:
                if "bbox" in a and a["bbox"] is not None:
                    x,y,w,h = a["bbox"]
                    gt_boxes.append([x, y, x+w, y+h])
                elif "segmentation" in a and a["segmentation"]:
                    xs = a["segmentation"][0][0::2]; ys = a["segmentation"][0][1::2]
                    x1,x2 = min(xs), max(xs); y1,y2 = min(ys), max(ys)
                    gt_boxes.append([x1, y1, x2, y2])
            gt_boxes = np.array(gt_boxes, dtype=np.float32) if len(gt_boxes)>0 else np.zeros((0,4), dtype=np.float32)

            # 推理
            x = tf.expand_dims(tf.convert_to_tensor(feats2d), 0)
            det_obj, det_cls, det_box, seg_logit = model(x, training=False)
            seg_prob = tf.nn.sigmoid(seg_logit[0]).numpy()[:,:,0]

            obj = tf.nn.sigmoid(det_obj[0])[:,:,0].numpy()
            cls = tf.nn.sigmoid(det_cls[0]).numpy()
            score_map = obj[...,None] * cls

            # 取分数并过滤
            Hp_, Wp_, K = score_map.shape
            scores = score_map.reshape(-1)
            order = np.argsort(-scores)
            ys, xs, ks = np.unravel_index(order, (Hp_, Wp_, K))
            keep = scores[order] > conf_thr
            ys, xs, ks = ys[keep], xs[keep], ks[keep]
            sel_scores = scores[order][keep]

            # 解码到像素坐标
            boxes_abs = decode_boxes(det_box[0], patch_size, Hp, Wp).numpy()
            if ys.size > 0:
                cxcywh = boxes_abs[ys, xs, :]
                xyxy = np.zeros_like(cxcywh)
                xyxy[:,0] = cxcywh[:,0] - cxcywh[:,2]/2
                xyxy[:,1] = cxcywh[:,1] - cxcywh[:,3]/2
                xyxy[:,2] = cxcywh[:,0] + cxcywh[:,2]/2
                xyxy[:,3] = cxcywh[:,1] + cxcywh[:,3]/2

                # NMS
                sel = tf.image.non_max_suppression(
                    boxes=tf.convert_to_tensor(xyxy, dtype=tf.float32),
                    scores=tf.convert_to_tensor(sel_scores, dtype=tf.float32),
                    max_output_size=max_det,
                    iou_threshold=nms_iou
                ).numpy()
                pred_xyxy = xyxy[sel]
                pred_scores = sel_scores[sel]
            else:
                pred_xyxy = np.zeros((0,4), dtype=np.float32)
                pred_scores = np.zeros((0,), dtype=np.float32)

            # --- 计算单图指标 ---
            seg_bin = (seg_prob >= 0.5).astype(np.uint8)
            inter = (seg_bin & gt_mask).sum()
            union = (seg_bin | gt_mask).sum() + 1e-6
            seg_iou = float(inter/union)
            ap_pix = pixel_ap(seg_prob, gt_mask)
            if ap_pix is None: ap_pix = 0.0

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

            # --- MODIFIED CALL ---
            # 可视化
            title = f"{key} | segIoU={seg_iou:.3f}, pixAP={ap_pix:.3f}, pred={num_pred}, gt={num_gt}, TP@0.5={tp_cnt}, mIoU(TP)={mean_iou_tp:.3f}"
            out_path = os.path.join(save_dir, f"vis_{key}.png")
            # 【修改点】将缩放后的原始图片传入可视化函数
            vis_one(orig_img_resized, seg_prob, pred_xyxy, pred_scores, gt_mask, gt_boxes, out_path, title_text=title)

            # CSV 行
            writer.writerow([key, f"{seg_iou:.6f}", f"{ap_pix:.6f}", num_pred, num_gt, tp_cnt, f"{mean_iou_tp:.6f}"])

            # 进度条摘要
            seg_ious.append(seg_iou)
            if ap_pix is not None: seg_aps.append(ap_pix)
            pbar.set_postfix(segIoU=np.mean(seg_ious), pixAP=np.mean(seg_aps) if len(seg_aps)>0 else 0.0)

    # --- 汇总检测 mAP@0.5 ---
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
        for i in range(len(precision)-2, -1, -1):
            precision[i] = max(precision[i], precision[i+1])
        rec_points = np.concatenate(([0.0], recall, [1.0]))
        prec_points = np.concatenate(([1.0], precision, [0.0]))
        det_map50 = 0.0
        for i in range(len(rec_points)-1):
            det_map50 += (rec_points[i+1]-rec_points[i]) * prec_points[i+1]
        det_map50 = float(det_map50)

    seg_miou = float(np.mean(seg_ious)) if len(seg_ious)>0 else 0.0
    seg_map_pix = float(np.mean(seg_aps)) if len(seg_aps)>0 else 0.0
    det_mean_iou_tp = float(np.mean(det_tp_ious)) if len(det_tp_ious)>0 else 0.0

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
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--npz", required=True, help="测试/验证集 *_dino_dataset.npz 路径")
    ap.add_argument("--weights", default="patch_head_tf.keras", help="训练保存的权重或完整模型文件路径(.keras, .h5)")
    ap.add_argument("--image_size", type=int, default=768)
    ap.add_argument("--patch_size", type=int, default=16)
    ap.add_argument("--num_classes", type=int, default=-1, help="<=0 时自动推断")
    ap.add_argument("--conf_thr", type=float, default=0.25)
    ap.add_argument("--nms_iou", type=float, default=0.50)
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--limit", type=int, default=-1, help="只可视化前 N 张，<=0 表示全部")
    ap.add_argument("--save_dir", type=str, default="runs/infer_vis")
    args = ap.parse_args()

    run_infer(npz_path=args.npz,
              weights=args.weights,
              image_size=args.image_size,
              patch_size=args.patch_size,
              num_classes=args.num_classes,
              conf_thr=args.conf_thr,
              nms_iou=args.nms_iou,
              max_det=args.max_det,
              limit=(args.limit if args.limit and args.limit>0 else -1),
              save_dir=args.save_dir)

if __name__ == "__main__":
    main()
