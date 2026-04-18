# -*- coding: utf-8 -*-
"""
utils.py
通用工具函数
"""

import os
import json
import numpy as np
import cv2


def resize_rule(H0, W0, image_size, patch_size):
    """与特征提取时保持一致：长边=H'，宽按比例并向下取整到 patch 对齐。"""
    new_h = int(image_size)
    new_w = int(W0 * new_h / H0)
    new_w = (new_w // patch_size) * patch_size
    Hp = new_h // patch_size
    Wp = new_w // patch_size
    return new_h, new_w, Hp, Wp


def decode_label_bytes(label_bytes, H0, W0):
    """
    解析 label_bytes -> {width,height, anns:[{category_id, bbox?, segmentation?}, ...]}
    - 若是 COCO-JSON：直接返回
    - 若是 YOLO 文本：按归一化坐标解析 -> 转成 COCO 风格（单位为像素，基于 H0/W0）
    """
    if label_bytes is None or len(label_bytes) == 0:
        return {"width": W0, "height": H0, "anns": []}

    raw = label_bytes.tobytes() if isinstance(label_bytes, np.ndarray) else label_bytes
    txt = raw.decode("utf-8", "replace").strip()

    # 尝试 JSON
    try:
        jd = json.loads(txt)
        if "width" not in jd:
            jd["width"] = W0
        if "height" not in jd:
            jd["height"] = H0
        if "anns" not in jd:
            jd["anns"] = []
        return jd
    except Exception:
        pass

    # YOLO 文本
    anns = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            cls = int(float(parts[0]))
            vals = [float(x) for x in parts[1:]]
        except Exception:
            continue
        bbox = None
        poly = None
        if len(vals) == 4:
            cx, cy, w, h = vals
            x1 = (cx - w / 2.0) * W0
            y1 = (cy - h / 2.0) * H0
            bbox = [max(0.0, x1), max(0.0, y1), max(1.0, w * W0), max(1.0, h * H0)]
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs = vals[0::2]
            ys = vals[1::2]
            poly = []
            for x, y in zip(xs, ys):
                poly += [float(np.clip(x * W0, 0, W0 - 1)), float(np.clip(y * H0, 0, H0 - 1))]
            xs2 = poly[0::2]
            ys2 = poly[1::2]
            x_min, x_max = min(xs2), max(xs2)
            y_min, y_max = min(ys2), max(ys2)
            bbox = [x_min, y_min, max(1.0, x_max - x_min), max(1.0, y_max - y_min)]
        elif len(vals) >= 9 and ((len(vals) - 4) % 2 == 0):
            cx, cy, w, h = vals[:4]
            x1 = (cx - w / 2.0) * W0
            y1 = (cy - h / 2.0) * H0
            bbox = [max(0.0, x1), max(0.0, y1), max(1.0, w * W0), max(1.0, h * H0)]
            xs = vals[4::2]
            ys = vals[5::2]
            poly = []
            for x, y in zip(xs, ys):
                poly += [float(np.clip(x * W0, 0, W0 - 1)), float(np.clip(y * H0, 0, H0 - 1))]
        anns.append({
            "category_id": int(cls),
            **({"bbox": bbox} if bbox else {}),
            **({"segmentation": [poly]} if poly else {})
        })
    return {"width": W0, "height": H0, "anns": anns}


def scale_anns_to_resized(jd, new_h, new_w, H0, W0):
    """把 COCO 风格标注从原图尺寸缩放到 new_h/new_w 下."""
    sx = new_w / float(W0)
    sy = new_h / float(H0)
    out = []
    for a in jd.get("anns", []):
        b = dict(a)
        if "bbox" in a and a["bbox"] is not None:
            x, y, w, h = a["bbox"]
            b["bbox"] = [x * sx, y * sy, w * sx, h * sy]
        if "segmentation" in a and a["segmentation"]:
            new_segs = []
            for poly in a["segmentation"]:
                p = []
                for i in range(0, len(poly), 2):
                    p += [poly[i] * sx, poly[i + 1] * sy]
                new_segs.append(p)
            b["segmentation"] = new_segs
        out.append(b)
    return {"width": int(new_w), "height": int(new_h), "anns": out}


def rasterize_union_mask(new_h, new_w, anns):
    """把实例 polygon 并为二值语义 mask。"""
    mask = np.zeros((new_h, new_w), dtype=np.uint8)
    polys = []
    for a in anns:
        segs = a.get("segmentation")
        if not segs:
            continue
        for poly in segs:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            polys.append(pts.astype(np.int32))
    if polys:
        cv2.fillPoly(mask, polys, 1)
    return mask


def box_xywh_to_xyxy(box):
    x, y, w, h = box
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def bbox_iou_xyxy(a, b):
    """a: [N,4], b:[M,4] in xyxy."""
    N, M = a.shape[0], b.shape[0]
    ious = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        ax1, ay1, ax2, ay2 = a[i]
        aarea = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        for j in range(M):
            bx1, by1, bx2, by2 = b[j]
            w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            h = max(0.0, min(ay2, by2) - max(ay1, by1))
            inter = w * h
            barea = max(0, bx2 - bx1) * max(0, by2 - by1)
            union = aarea + barea - inter + 1e-6
            ious[i, j] = inter / union
    return ious


def infer_num_classes(npz_path):
    """从npz文件中推断类别数"""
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
