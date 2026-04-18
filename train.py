# -*- coding: utf-8 -*-
"""
TensorFlow 2.17
DINOv3 预提特征 + （可选）原图（下采样到 patch 网格）一起作为 backbone 输入，
多锚网格检测头（每格 A 个预测）+ 实例分割（YOLACT-style 原型掩码）。

改动要点：
1) 可选完全不加载原图 (--use_rgb 0)，仅用 DINO 特征 + 坐标；
2) 分割头可与主干断梯度 (--detach_seg 1)；
3) 分割系数可做 L1 归一化 (--coeff_norm l1)；
4) 分割正样本子采样 (--max_seg_pos 128 默认)；
5) 评估/导出：对 logits 先 sigmoid 再阈值，且按预测框裁剪 ROI；
6) 可选分割权重 warmup + ramp (--seg_warmup, --seg_ramp, --seg_target)。

NPZ 键：
  {key}_features     : float16/float32 (HW, C)
  {key}_image_jpeg   : uint8  (N,)            [可选：--use_rgb 0 时不会读取]
  {key}_image_hw     : int32  [H, W, C]
  {key}_label_bytes  : uint8  (N,)

示例（仅 DINO 特征，单类小目标，先只训检测）：
CUDA_VISIBLE_DEVICES=3 python train.py \
  --train_npz /home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/train_dino_dataset.npz \
  --valid_npz /home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/valid_dino_dataset.npz \
  --image_size 768 --patch_size 16 --batch_size 32 --epochs 30 \
  --anchors_per_cell 1 --pos_radius 0 --lr 3e-4 \
  --score_mode obj --score_thresh 0.0 --cls_weight 0 \
  --use_rgb 1 --seg_weight 0.0 --num_protos 16 \
  >>train.log
"""

import os
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import argparse
import json
import numpy as np
import tensorflow as tf

# -------------------- 工具 -------------------- #
def set_seed(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)

def decode_label_bytes(arr_uint8: np.ndarray) -> str:
    return bytes(memoryview(arr_uint8)).decode("utf-8") if arr_uint8.size else ""

def parse_yolo_txt(txt: str) -> np.ndarray:
    if not txt or not txt.strip():
        return np.zeros((0, 5), np.float32)
    rows = []
    for ln in txt.strip().splitlines():
        p = ln.strip().split()
        if len(p) >= 5:
            c, x, y, w, h = p[:5]
            rows.append([float(c), float(x), float(y), float(w), float(h)])
    return np.array(rows, np.float32) if rows else np.zeros((0, 5), np.float32)

def str2bool(x):
    if isinstance(x, bool): return x
    if isinstance(x, (int, np.integer)): return int(x) != 0
    s = str(x).strip().lower()
    return s in ("1","true","t","yes","y","on")

def list_sample_names(npz):
    return sorted(k[:-9] for k in npz.files if k.endswith("_features"))

def infer_grid(feats_len: int, image_size: int, patch_size: int):
    h_p = image_size // patch_size
    w_p = feats_len // h_p
    if h_p * w_p != feats_len:
        raise ValueError("patch grid 无法整除，请检查 image_size/patch_size")
    return h_p, w_p

def boxes_cxcywh_to_xyxy(b):
    cx, cy, w, h = tf.unstack(b, axis=-1)
    x1 = tf.clip_by_value(cx - w/2., 0., 1.)
    y1 = tf.clip_by_value(cy - h/2., 0., 1.)
    x2 = tf.clip_by_value(cx + w/2., 0., 1.)
    y2 = tf.clip_by_value(cy + h/2., 0., 1.)
    return tf.stack([x1, y1, x2, y2], axis=-1)

def boxes_xyxy_to_yxyx(b):
    x1, y1, x2, y2 = tf.unstack(b, axis=-1)
    return tf.stack([y1, x1, y2, x2], axis=-1)

def giou_loss_xyxy(pred_xyxy, tgt_xyxy, eps=1e-9):
    px1, py1, px2, py2 = tf.unstack(pred_xyxy, axis=-1)
    tx1, ty1, tx2, ty2 = tf.unstack(tgt_xyxy,  axis=-1)
    ix1 = tf.maximum(px1, tx1); iy1 = tf.maximum(py1, ty1)
    ix2 = tf.minimum(px2, tx2); iy2 = tf.minimum(py2, ty2)
    inter = tf.maximum(0., ix2 - ix1) * tf.maximum(0., iy2 - iy1)
    area_p = tf.maximum(0., px2 - px1) * tf.maximum(0., py2 - py1)
    area_t = tf.maximum(0., tx2 - tx1) * tf.maximum(0., ty2 - ty1)
    union = area_p + area_t - inter + eps
    iou = inter / union
    cx1 = tf.minimum(px1, tx1); cy1 = tf.minimum(py1, ty1)
    cx2 = tf.maximum(px2, tx2); cy2 = tf.maximum(py2, ty2)
    c_area = tf.maximum(0., cx2 - cx1) * tf.maximum(0., cy2 - cy1) + eps
    giou = iou - (c_area - union) / c_area
    return tf.expand_dims(1.0 - giou, axis=-1)

# -------- COCO/YOLO 标签解析与掩码工具 -------- #
def _looks_like_json(s: str) -> bool:
    s = s.strip()
    return (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))

def _rle_counts_to_mask_uncompressed(size_hw, counts):
    h, w = int(size_hw[0]), int(size_hw[1])
    total = h * w
    arr = np.zeros((total,), np.uint8)
    idx = 0; val = 0
    for c in counts:
        c = int(c)
        if c <= 0:
            continue
        end = min(idx + c, total)
        if val == 1:
            arr[idx:end] = 1
        idx = end
        val ^= 1
        if idx >= total:
            break
    return arr.reshape(h, w, order="F")

def _polygons_to_mask(polys_norm, h, w):
    if not polys_norm:
        return np.zeros((h, w), np.float32)
    ys = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
    xs = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
    grid_x, grid_y = np.meshgrid(xs, ys)  # (h,w)

    mask = np.zeros((h*w,), np.float32)
    px = grid_x.reshape(-1)
    py = grid_y.reshape(-1)
    for poly in polys_norm:
        if not poly or len(poly) < 6:
            continue
        pts = np.array(poly, np.float32).reshape(-1, 2)
        x = pts[:, 0]; y = pts[:, 1]
        inside = np.zeros_like(px, dtype=bool)
        j = len(x) - 1
        for i in range(len(x)):
            xi, yi = x[i], y[i]; xj, yj = x[j], y[j]
            denom = np.clip(yj - yi, 1e-12, None)
            cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / denom + xi)
            inside ^= cond
            j = i
        mask += inside.astype(np.float32)
    mask = np.clip(mask, 0, 1).reshape(h, w)
    return mask.astype(np.float32)

def parse_label_any(npz, key) -> tuple:
    """
    返回：
      classes:  (N,) int32
      boxes:    (N,4) float32  cx,cy,w,h 归一化到[0,1]
      segs:     list 长度 N，每项为 None / polygons_norm(list) / {"rle_uncompressed":True,"size":[h,w],"mask":np.ndarray}
      seg_valid:(N,) bool
      img_hw:   (H_img, W_img, C)
    """
    img_hw = np.array(npz[f"{key}_image_hw"], np.int32)
    H_img, W_img = int(img_hw[0]), int(img_hw[1])

    raw = decode_label_bytes(npz[f"{key}_label_bytes"])
    if not _looks_like_json(raw):
        y = parse_yolo_txt(raw)  # (N,5): cls cx cy w h （归一化）
        if y.shape[0] == 0:
            return np.zeros((0,), np.int32), np.zeros((0,4), np.float32), [], np.zeros((0,), bool), img_hw
        classes = y[:, 0].astype(np.int32)
        boxes   = y[:, 1:5].astype(np.float32)
        segs    = [None for _ in range(y.shape[0])]
        seg_valid = np.zeros((y.shape[0],), dtype=bool)
        return classes, boxes, segs, seg_valid, img_hw

    jd = json.loads(raw)
    anns = jd.get("anns", jd if isinstance(jd, list) else [])
    classes, boxes, segs, seg_valid = [], [], [], []
    for ann in anns:
        cid = int(ann.get("category_id", 0))
        bx  = ann.get("bbox", None)  # [x,y,w,h] 像素
        if bx is None or len(bx) < 4:
            continue
        x, y, w, h = [float(v) for v in bx[:4]]
        cx = (x + 0.5*w) / max(W_img, 1)
        cy = (y + 0.5*h) / max(H_img, 1)
        bw = w / max(W_img, 1)
        bh = h / max(H_img, 1)
        classes.append(cid)
        boxes.append([cx, cy, bw, bh])

        seg = ann.get("segmentation", None)
        if seg is None:
            segs.append(None); seg_valid.append(False); continue
        if isinstance(seg, list):
            polys_norm = []
            for poly in seg:
                if len(poly) >= 6:
                    pr = np.array(poly, np.float32)
                    pr[0::2] /= max(W_img, 1)
                    pr[1::2] /= max(H_img, 1)
                    polys_norm.append(pr.tolist())
            segs.append(polys_norm if len(polys_norm) else None)
            seg_valid.append(len(polys_norm) > 0)
        elif isinstance(seg, dict) and "counts" in seg and "size" in seg:
            counts = seg["counts"]
            size   = seg["size"][:2]  # [h,w]
            if isinstance(counts, list):
                m = _rle_counts_to_mask_uncompressed(size, counts)  # (h,w) 0/1
                segs.append({"rle_uncompressed": True, "size": size, "mask": m})
                seg_valid.append(True)
            else:
                segs.append(None); seg_valid.append(False)
        else:
            segs.append(None); seg_valid.append(False)

    if len(classes) == 0:
        return np.zeros((0,), np.int32), np.zeros((0,4), np.float32), [], np.zeros((0,), bool), img_hw

    return (np.array(classes, np.int32),
            np.array(boxes,   np.float32),
            segs,
            np.array(seg_valid, bool),
            img_hw)

# -------------------- 数据集 -------------------- #
def scan_npz_stats(npz_path, image_size, patch_size):
    data = np.load(npz_path, allow_pickle=False)
    names = list_sample_names(data)
    if not names:
        raise RuntimeError(f"{npz_path} 内没有样本")
    w_max = 0
    cls_max = -1
    for k in names:
        feats = data[f"{k}_features"]
        h_p, w_p = infer_grid(len(feats), image_size, patch_size)
        w_max = max(w_max, w_p)
        classes, boxes, segs, seg_valid, _ = parse_label_any(data, k)
        if classes.size:
            cls_max = max(cls_max, int(classes.max()))
    num_classes = cls_max + 1 if cls_max >= 0 else 1
    return w_max, num_classes, names

def _decode_and_downsample_rgb(npz, key, h, w):
    """解码 JPEG 并下采样到 (h,w,3)（与 patch 网格对齐）"""
    arr = npz[f"{key}_image_jpeg"]
    img_bytes = bytes(memoryview(arr))
    img = tf.io.decode_jpeg(img_bytes, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)  # [0,1]
    img_small = tf.image.resize(img, [h, w], method=tf.image.ResizeMethod.AREA)
    return img_small.numpy()

def _rasterize_one_instance_mask(seg_item, h, w, pad_w):
    if seg_item is None:
        m = np.zeros((h, w), np.float32)
        if pad_w > 0: m = np.pad(m, ((0,0),(0,pad_w)), mode="constant")
        return m, False
    if isinstance(seg_item, dict) and seg_item.get("rle_uncompressed", False):
        m = seg_item["mask"].astype(np.float32)  # (h_img,w_img)
        m = tf.image.resize(m[..., None], [h, w], method=tf.image.ResizeMethod.AREA).numpy()[..., 0]
        m = (m >= 0.5).astype(np.float32)
        if pad_w > 0: m = np.pad(m, ((0,0),(0,pad_w)), mode="constant")
        return m, True
    if isinstance(seg_item, list):
        m = _polygons_to_mask(seg_item, h, w)
        if pad_w > 0: m = np.pad(m, ((0,0),(0,pad_w)), mode="constant")
        return m, True
    m = np.zeros((h, w), np.float32)
    if pad_w > 0: m = np.pad(m, ((0,0),(0,pad_w)), mode="constant")
    return m, False

def make_generator(npz_path, names, image_size, patch_size, w_max, num_classes,
                   anchors_per_cell=3, max_boxes=200, prefer_small=True, pos_radius=1,
                   use_rgb=True):
    """
    x: feats(H,W_max,C), rgb(H,W_max,3), mask(H,W_max,1), img_hw(3,)
    y: obj(H,W_max,A,1), cls(H,W_max,A,K), box(H,W_max,A,4), valid_mask(H,W_max,1),
       gt_boxes(max_boxes,4), gt_classes(max_boxes,), gt_counts(1,),
       assign_map(H,W_max,A), gt_masks(max_boxes,H,W_max), gt_masks_valid(max_boxes,)
    """
    data = np.load(npz_path, allow_pickle=False)
    H = image_size // patch_size
    K = num_classes
    A = anchors_per_cell

    for k in names:
        feats = data[f"{k}_features"].astype(np.float32, copy=False)  # (HW,C)
        C = feats.shape[1]
        h, w = infer_grid(len(feats), image_size, patch_size)
        feats = feats.reshape(h, w, C)

        # rgb：可选跳过 JPEG 解码
        if use_rgb:
            rgb = _decode_and_downsample_rgb(data, k, h, w).astype(np.float32)
        else:
            rgb = np.zeros((h, w, 3), np.float32)

        # pad
        pad_w = w_max - w
        if pad_w > 0:
            feats = np.pad(feats, ((0,0),(0,pad_w),(0,0)), mode="constant")
            rgb   = np.pad(rgb,   ((0,0),(0,pad_w),(0,0)), mode="constant")
        valid_mask = np.zeros((h, w_max, 1), np.float32)
        valid_mask[:, :w, 0] = 1.

        # 标签解析
        classes, gt_boxes, segs, seg_valid, img_hw = parse_label_any(data, k)  # boxes: cx,cy,w,h (norm)

        # 监督张量
        obj = np.zeros((h, w_max, A, 1), np.float32)
        cls = np.zeros((h, w_max, A, K), np.float32)
        box = np.zeros((h, w_max, A, 4), np.float32)
        assign_map = -np.ones((h, w_max, A), np.int32)  # 每正锚对应的 GT 索引

        # 固定长度 GT
        n = gt_boxes.shape[0]
        gt_boxes_pad   = np.zeros((max_boxes, 4), np.float32)
        gt_classes_pad = np.zeros((max_boxes,), np.int32) - 1
        gt_masks_pad   = np.zeros((max_boxes, h, w_max), np.float32)
        gt_masks_valid = np.zeros((max_boxes,), np.float32)

        if n > 0:
            k_lim = min(n, max_boxes)
            gt_boxes_pad[:k_lim]   = gt_boxes[:k_lim]
            gt_classes_pad[:k_lim] = classes[:k_lim]

            # 栅格化每个实例的掩码
            for ii in range(k_lim):
                m, ok = _rasterize_one_instance_mask(segs[ii] if ii < len(segs) else None, h, w, pad_w)
                gt_masks_pad[ii]   = m
                ok2 = bool(ok and (seg_valid[min(ii, len(seg_valid)-1)] if len(seg_valid) > 0 else ok))
                gt_masks_valid[ii] = 1.0 if ok2 else 0.0

            # positive 分配
            yi = np.clip((gt_boxes[:k_lim,1]*h).astype(np.int32), 0, h-1)
            xi = np.clip((gt_boxes[:k_lim,0]*w).astype(np.int32), 0, w-1)
            areas = gt_boxes[:k_lim,2] * gt_boxes[:k_lim,3]

            slots  = -np.ones((h, w, A), dtype=np.int32)
            order = np.argsort(areas) if prefer_small else np.arange(k_lim)
            for nn in order:
                i0, j0 = int(yi[nn]), int(xi[nn])
                for di in range(-pos_radius, pos_radius+1):
                    for dj in range(-pos_radius, pos_radius+1):
                        ii_, jj_ = i0 + di, j0 + dj
                        if 0 <= ii_ < h and 0 <= jj_ < w:
                            for aa in range(A):
                                if slots[ii_, jj_, aa] < 0:
                                    slots[ii_, jj_, aa] = nn
                                    break
            # 写入监督与 assign_map
            pos_idx = np.where(slots >= 0)  # (ii,jj,aa)
            for ii_, jj_, aa in zip(*pos_idx):
                n_ = int(slots[ii_, jj_, aa])
                obj[ii_, jj_, aa, 0] = 1.
                cls[ii_, jj_, aa, gt_classes_pad[n_]] = 1.
                box[ii_, jj_, aa] = gt_boxes_pad[n_]
                assign_map[ii_, jj_, aa] = n_

        x = {"feats": feats, "rgb": rgb, "mask": valid_mask, "img_hw": img_hw.astype(np.int32)}
        y = {
            "obj": obj, "cls": cls, "box": box, "valid_mask": valid_mask,
            "gt_boxes": gt_boxes_pad, "gt_classes": gt_classes_pad,
            "gt_counts": np.array([n], np.int32),
            "assign_map": assign_map,
            "gt_masks": gt_masks_pad, "gt_masks_valid": gt_masks_valid,
        }
        yield x, y

def build_dataset(npz_path, image_size=768, patch_size=16,
                  batch_size=2, shuffle=True, max_boxes=200,
                  w_max_override=None, num_classes_override=None,
                  anchors_per_cell=3, pos_radius=1, use_rgb=True):
    w_max, num_classes, names = scan_npz_stats(npz_path, image_size, patch_size)
    if w_max_override is not None:
        w_max = int(w_max_override)
    if num_classes_override is not None:
        num_classes = int(num_classes_override)

    data0 = np.load(npz_path, allow_pickle=False)
    k0 = list_sample_names(data0)[0]
    C0 = data0[f"{k0}_features"].shape[1]
    H0 = image_size // patch_size
    A  = anchors_per_cell

    gen = lambda: make_generator(npz_path, names, image_size, patch_size,
                                 w_max, num_classes,
                                 anchors_per_cell=A, max_boxes=max_boxes,
                                 pos_radius=pos_radius, use_rgb=use_rgb)

    output_signature = (
        {
            "feats":  tf.TensorSpec(shape=(H0, w_max, C0), dtype=tf.float32),
            "rgb":    tf.TensorSpec(shape=(H0, w_max, 3),  dtype=tf.float32),
            "mask":   tf.TensorSpec(shape=(H0, w_max, 1),  dtype=tf.float32),
            "img_hw": tf.TensorSpec(shape=(3,),            dtype=tf.int32),
        },
        {
            "obj":        tf.TensorSpec(shape=(H0, w_max, A, 1),           dtype=tf.float32),
            "cls":        tf.TensorSpec(shape=(H0, w_max, A, num_classes), dtype=tf.float32),
            "box":        tf.TensorSpec(shape=(H0, w_max, A, 4),           dtype=tf.float32),
            "valid_mask": tf.TensorSpec(shape=(H0, w_max, 1),              dtype=tf.float32),
            "gt_boxes":   tf.TensorSpec(shape=(max_boxes, 4),              dtype=tf.float32),
            "gt_classes": tf.TensorSpec(shape=(max_boxes,),                dtype=tf.int32),
            "gt_counts":  tf.TensorSpec(shape=(1,),                        dtype=tf.int32),
            "assign_map": tf.TensorSpec(shape=(H0, w_max, A),              dtype=tf.int32),
            "gt_masks":   tf.TensorSpec(shape=(max_boxes, H0, w_max),      dtype=tf.float32),
            "gt_masks_valid": tf.TensorSpec(shape=(max_boxes,),            dtype=tf.float32),
        }
    )

    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)
    if shuffle:
        ds = ds.shuffle(1024, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)

    meta = {
        "H": H0, "W_max": w_max, "C": C0, "A": A, "num_classes": num_classes,
        "image_size": image_size, "patch_size": patch_size
    }
    return ds, meta

# -------------------- 模型 -------------------- #
class DinoGridDetector(tf.keras.Model):
    def __init__(self, num_classes, anchors_per_cell=3, channels=256,
                 w_obj=1.0, w_cls=1.0, w_box=2.0, w_seg=1.0, num_protos=32,
                 use_rgb=True, detach_seg=False, coeff_norm="none", max_seg_pos=128, **kwargs):
        super().__init__(**kwargs)
        self.K = num_classes
        self.A = anchors_per_cell
        self.w_obj, self.w_cls, self.w_box, self.w_seg = w_obj, w_cls, w_box, w_seg
        self.P = num_protos
        self.use_rgb = bool(use_rgb)
        self.detach_seg = bool(detach_seg)
        assert coeff_norm in ("none","l1")
        self.coeff_norm = coeff_norm
        self.max_seg_pos = int(max_seg_pos)

        # 融合输入：DINO特征 + (可选)RGB + CoordConv
        self.rgb_embed = tf.keras.layers.Conv2D(64, 1, padding="same", activation="relu")
        self.reduce    = tf.keras.layers.Conv2D(channels, 1, padding="same", activation="relu")
        self.conv1     = tf.keras.layers.Conv2D(channels, 3, padding="same", activation="relu")
        self.conv2     = tf.keras.layers.Conv2D(channels, 3, padding="same", activation="relu")

        # 多锚头：每格 A 个预测
        self.obj_head = tf.keras.layers.Conv2D(self.A, 1, padding="same", activation=None, name="obj_logits")
        self.cls_head = tf.keras.layers.Conv2D(self.A * self.K, 1, padding="same", activation=None, name="cls_logits")
        self.box_head = tf.keras.layers.Conv2D(self.A * 4,   1, padding="same", activation=None, name="box_raw")

        # 分割头：prototype + coeff
        self.proto_head = tf.keras.layers.Conv2D(self.P, 1, padding="same", activation=None, name="mask_proto")
        self.coeff_head = tf.keras.layers.Conv2D(self.A * self.P, 1, padding="same", activation=None, name="mask_coeff")

        # 监控指标
        self.loss_tracker  = tf.keras.metrics.Mean(name="loss")
        self.obj_loss_trk  = tf.keras.metrics.Mean(name="obj_loss")
        self.cls_loss_trk  = tf.keras.metrics.Mean(name="cls_loss")
        self.box_loss_trk  = tf.keras.metrics.Mean(name="box_loss")
        self.seg_loss_trk  = tf.keras.metrics.Mean(name="seg_loss")
        self.pos_cnt_trk   = tf.keras.metrics.Mean(name="pos_per_img")

    @property
    def metrics(self):
        return [self.loss_tracker, self.obj_loss_trk, self.cls_loss_trk, self.box_loss_trk, self.seg_loss_trk, self.pos_cnt_trk]

    def _coord_grid(self, x):
        B = tf.shape(x)[0]; H = tf.shape(x)[1]; W = tf.shape(x)[2]
        y = (tf.cast(tf.range(H), tf.float32) + 0.5) / tf.cast(H, tf.float32)
        x_ = (tf.cast(tf.range(W), tf.float32) + 0.5) / tf.cast(W, tf.float32)
        yv = tf.tile(tf.reshape(y, [1, H, 1, 1]), [B, 1, W, 1])
        xv = tf.tile(tf.reshape(x_, [1, 1, W, 1]), [B, H, 1, 1])
        return tf.concat([yv, xv], axis=-1)

    def call(self, inputs, training=False):
        f = inputs["feats"]      # (B,H,W,Cf)
        r = inputs["rgb"]        # (B,H,W,3)
        g = self._coord_grid(f)  # (B,H,W,2)

        if self.use_rgb:
            r = self.rgb_embed(r)    # (B,H,W,64)
            x = tf.concat([f, r, g], axis=-1)
        else:
            x = tf.concat([f, g], axis=-1)

        x = self.reduce(x); x = self.conv1(x); x = self.conv2(x)

        # 检测头走 x，分割头可选择断梯度
        seg_x = tf.stop_gradient(x) if self.detach_seg else x

        obj_logits = self.obj_head(x)                          # (B,H,W,A)
        cls_logits = self.cls_head(x)                          # (B,H,W,A*K)
        box_raw    = self.box_head(x)                          # (B,H,W,A*4)

        # 分割
        proto = self.proto_head(seg_x)                         # (B,H,W,P)
        coeff = self.coeff_head(seg_x)                         # (B,H,W,A*P)

        B, H, W = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        obj_logits = tf.reshape(obj_logits, [B, H, W, self.A, 1])
        cls_logits = tf.reshape(cls_logits, [B, H, W, self.A, self.K])
        box_raw    = tf.reshape(box_raw,    [B, H, W, self.A, 4])
        coeff      = tf.reshape(coeff,      [B, H, W, self.A, self.P])

        obj = tf.sigmoid(obj_logits)
        cls = tf.sigmoid(cls_logits)
        box = tf.sigmoid(box_raw)

        return {
            "obj": obj, "cls": cls, "box": box,
            "obj_logits": obj_logits, "cls_logits": cls_logits, "box_raw": box_raw,
            "mask_proto": proto, "mask_coeff": coeff
        }

    def _sigmoid_focal_logits(self, logits, targets, alpha=0.25, gamma=2.0):
        ce = tf.nn.sigmoid_cross_entropy_with_logits(labels=targets, logits=logits)
        p  = tf.sigmoid(logits)
        p_t = targets * p + (1. - targets) * (1. - p)
        return (targets * alpha + (1. - targets) * (1. - alpha)) * tf.pow(1. - p_t, gamma) * ce

    def _compute_seg_loss(self, y_true, y_pred):
        if self.w_seg <= 0.0:
            return tf.constant(0.0, dtype=tf.float32)

        valid = y_true["valid_mask"]               # (B,H,W,1)
        assign_map = y_true["assign_map"]          # (B,H,W,A)  int32，-1表示负样本
        gt_masks = y_true["gt_masks"]              # (B,max_boxes,H,W)
        gt_masks_valid = y_true["gt_masks_valid"]  # (B,max_boxes,)
        gt_box_t = y_true["box"]                   # (B,H,W,A,4)

        proto = y_pred["mask_proto"]               # (B,H,W,P)
        coeff = y_pred["mask_coeff"]               # (B,H,W,A,P)

        def loss_per_batch(batch_tensors):
            proto_b, coeff_b, assign_b, valid_b, gt_masks_b, gt_valid_b, gt_box_b = batch_tensors
            H = tf.shape(proto_b)[0]
            W = tf.shape(proto_b)[1]

            vmask_hw = tf.squeeze(valid_b, axis=-1) > 0.5          # (H,W) bool
            vmask_hwa = tf.broadcast_to(tf.expand_dims(vmask_hw, -1), tf.shape(assign_b))  # (H,W,A)

            pos_bool = tf.logical_and(assign_b >= 0, vmask_hwa)     # (H,W,A)
            pos_idx = tf.where(pos_bool)                            # (M,3) -> (i,j,a)
            M = tf.shape(pos_idx)[0]

            # 正样本子采样，缓解梯度放大
            def subsample(idx):
                k = tf.minimum(tf.shape(idx)[0], tf.constant(self.max_seg_pos, dtype=tf.int32))
                order = tf.random.shuffle(tf.range(tf.shape(idx)[0]))
                return tf.gather(idx, order[:k])
            pos_idx = tf.cond(M > self.max_seg_pos, lambda: subsample(pos_idx), lambda: pos_idx)

            def no_pos():
                return tf.constant(0.0, dtype=tf.float32)

            def has_pos():
                coeff_m = tf.gather_nd(coeff_b, pos_idx)            # (M,P)
                if self.coeff_norm == "l1":
                    coeff_m = coeff_m / (tf.reduce_sum(tf.abs(coeff_m), axis=-1, keepdims=True) + 1e-6)

                logits_hw_m = tf.tensordot(proto_b, tf.transpose(coeff_m), axes=[[2],[0]])  # (H,W,M)
                logits_m_hw = tf.transpose(logits_hw_m, [2,0,1])                             # (M,H,W)

                gt_ids = tf.gather_nd(assign_b, pos_idx)            # (M,)
                gt_ids = tf.cast(gt_ids, tf.int32)
                gt_valid_m = tf.gather(gt_valid_b, gt_ids)          # (M,)

                keep = tf.where(gt_valid_m > 0.5)[:, 0]

                def no_keep():
                    return tf.constant(0.0, dtype=tf.float32)

                def has_keep():
                    logits_k = tf.gather(logits_m_hw, keep)         # (Mk,H,W)
                    ids_k    = tf.gather(gt_ids, keep)              # (Mk,)
                    gt_mask_k= tf.gather(gt_masks_b, ids_k)         # (Mk,H,W)
                    gt_box_k = tf.gather_nd(gt_box_b, tf.gather(pos_idx, keep))  # (Mk,4)

                    # ROI 权重（基于 GT 框）
                    ys = (tf.cast(tf.range(H), tf.float32) + 0.5) / tf.cast(H, tf.float32)
                    xs = (tf.cast(tf.range(W), tf.float32) + 0.5) / tf.cast(W, tf.float32)
                    Y = tf.reshape(ys, [1, H, 1])  # (1,H,1)
                    X = tf.reshape(xs, [1, 1, W])  # (1,1,W)

                    cx = tf.reshape(gt_box_k[:,0], [-1,1,1])
                    cy = tf.reshape(gt_box_k[:,1], [-1,1,1])
                    bw = tf.reshape(gt_box_k[:,2], [-1,1,1])
                    bh = tf.reshape(gt_box_k[:,3], [-1,1,1])

                    roi = tf.cast((tf.abs(Y - cy) <= bh/2.0) & (tf.abs(X - cx) <= bw/2.0), tf.float32)  # (Mk,H,W)

                    valid_hw = tf.cast(vmask_hw, tf.float32)                   # (H,W)
                    valid_m  = tf.broadcast_to(valid_hw[None, ...], tf.shape(roi))  # (Mk,H,W)

                    # BCE with logits + ROI 加权（框内1.0，框外0.25；无效区域为0）
                    w = valid_m * (0.25 + 0.75 * roi)
                    ce = tf.nn.sigmoid_cross_entropy_with_logits(labels=gt_mask_k, logits=logits_k)
                    loss = tf.reduce_sum(ce * w) / (tf.reduce_sum(w) + 1e-6)
                    return loss

                return tf.cond(tf.shape(keep)[0] > 0, has_keep, no_keep)

            return tf.cond(tf.shape(pos_idx)[0] > 0, has_pos, no_pos)

        losses = tf.map_fn(
            loss_per_batch,
            (proto, coeff, assign_map, valid, gt_masks, gt_masks_valid, gt_box_t),
            fn_output_signature=tf.float32
        )
        return tf.reduce_mean(losses)

    def _compute_losses(self, y_true, y_pred):
        valid = y_true["valid_mask"]                      # (B,H,W,1)
        obj_t = y_true["obj"]                             # (B,H,W,A,1)
        cls_t = y_true["cls"]                             # (B,H,W,A,K)
        box_t = y_true["box"]                             # (B,H,W,A,4)

        obj_logits = y_pred["obj_logits"]                 # (B,H,W,A,1)
        cls_logits = y_pred["cls_logits"]                 # (B,H,W,A,K)
        box_p      = y_pred["box"]                        # (B,H,W,A,4)

        valid_a = tf.cast(tf.expand_dims(valid, axis=3), tf.float32)
        valid_a = tf.broadcast_to(valid_a, tf.shape(obj_t))

        focal = self._sigmoid_focal_logits(obj_logits, obj_t)
        pos_mask = obj_t * valid_a
        neg_mask = (1. - obj_t) * valid_a
        pos_loss = tf.reduce_sum(focal * pos_mask) / (tf.reduce_sum(pos_mask) + 1e-6)
        neg_loss = tf.reduce_sum(focal * neg_mask) / (tf.reduce_sum(neg_mask) + 1e-6)
        obj_loss = pos_loss + neg_loss

        cls_loss = 0.0
        if self.w_cls > 0.0:
            cls_all = tf.nn.sigmoid_cross_entropy_with_logits(labels=cls_t, logits=cls_logits)
            cls_all = tf.reduce_mean(cls_all, axis=-1, keepdims=True)     # (B,H,W,A,1)
            cls_loss = tf.reduce_sum(cls_all * pos_mask) / (tf.reduce_sum(pos_mask) + 1e-6)

        giou = giou_loss_xyxy(boxes_cxcywh_to_xyxy(box_p),
                              boxes_cxcywh_to_xyxy(box_t))                # (B,H,W,A,1)
        box_loss = tf.reduce_sum(giou * pos_mask) / (tf.reduce_sum(pos_mask) + 1e-6)

        seg_loss = self._compute_seg_loss(y_true, y_pred)

        total = self.w_obj*obj_loss + self.w_cls*cls_loss + self.w_box*box_loss + self.w_seg*seg_loss
        pos_per_img = tf.reduce_mean(tf.reduce_sum(pos_mask, axis=[1,2,3,4]))
        return total, obj_loss, cls_loss, box_loss, pos_per_img, seg_loss

    def train_step(self, data):
        x, y = data
        with tf.GradientTape() as tape:
            pred = self(x, training=True)
            total, obj_l, cls_l, box_l, pos_per_img, seg_l = self._compute_losses(y, pred)
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.loss_tracker.update_state(total)
        self.obj_loss_trk.update_state(obj_l)
        self.cls_loss_trk.update_state(cls_l)
        self.box_loss_trk.update_state(box_l)
        self.seg_loss_trk.update_state(seg_l)
        self.pos_cnt_trk.update_state(pos_per_img)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data
        pred = self(x, training=False)
        total, obj_l, cls_l, box_l, pos_per_img, seg_l = self._compute_losses(y, pred)
        self.loss_tracker.update_state(total)
        self.obj_loss_trk.update_state(obj_l)
        self.cls_loss_trk.update_state(cls_l)
        self.box_loss_trk.update_state(box_l)
        self.seg_loss_trk.update_state(seg_l)
        self.pos_cnt_trk.update_state(pos_per_img)
        return {m.name: m.result() for m in self.metrics}

# -------------------- 评估（bbox） -------------------- #
def evaluate_map50_iou(model, dataset, num_classes,
                       score_thresh=0.0, iou_thresh=0.5, max_dets=300,
                       score_mode="auto"):
    if score_mode == "auto":
        score_mode = "obj" if num_classes == 1 else "obj_x_cls"

    all_scores = [[] for _ in range(num_classes)]
    all_tp     = [[] for _ in range(num_classes)]
    all_fp     = [[] for _ in range(num_classes)]
    total_gt   = [0 for _ in range(num_classes)]
    tp_ious    = [[] for _ in range(num_classes)]

    for batch in dataset:
        x, y = batch
        pred = model(x, training=False)
        obj  = pred["obj"].numpy()        # (B,H,W,A,1)
        cls  = pred["cls"].numpy()        # (B,H,W,A,K)
        box  = pred["box"].numpy()        # (B,H,W,A,4)
        valid= y["valid_mask"].numpy()    # (B,H,W,1)

        gt_boxes   = y["gt_boxes"].numpy()
        gt_classes = y["gt_classes"].numpy()
        gt_counts  = y["gt_counts"].numpy().reshape(-1)

        B = obj.shape[0]
        for b in range(B):
            vmask = valid[b, ..., 0] > 0.5             # (H,W)
            H, W, A = obj[b].shape[0], obj[b].shape[1], obj[b].shape[2]
            mask3 = np.broadcast_to(vmask[..., None], (H, W, A))

            obj_b = obj[b, ..., 0][mask3]             # (N,)
            box_b = box[b][mask3]                     # (N,4)
            cls_b = cls[b][mask3]                     # (N,K)

            if box_b.shape[0] == 0:
                continue

            xyxy = boxes_cxcywh_to_xyxy(tf.constant(box_b))
            for c in range(num_classes):
                if score_mode == "obj":
                    scores = obj_b
                elif score_mode == "geo":
                    scores = np.sqrt(np.clip(obj_b, 1e-12, 1.0) * np.clip(cls_b[:,c], 1e-12, 1.0))
                else:
                    scores = obj_b * cls_b[:, c]

                keep = scores >= score_thresh
                if not np.any(keep):
                    continue
                boxes_c  = tf.boolean_mask(xyxy, keep)
                scores_c = tf.boolean_mask(scores, keep)

                yxyx = boxes_xyxy_to_yxyx(boxes_c)
                idx = tf.image.non_max_suppression(
                    boxes=yxyx, scores=scores_c,
                    max_output_size=max_dets, iou_threshold=iou_thresh
                )
                boxes_n = tf.gather(boxes_c, idx).numpy()
                scores_n= tf.gather(scores_c, idx).numpy()

                gtb   = gt_boxes[b][:gt_counts[b]]
                gtc   = gt_classes[b][:gt_counts[b]]
                gtb_c = gtb[gtc == c] if gtb.shape[0] > 0 else np.zeros((0,4), np.float32)
                if gtb_c.shape[0] > 0:
                    gtb_c = boxes_cxcywh_to_xyxy(tf.constant(gtb_c)).numpy()
                total_gt[c] += gtb_c.shape[0]

                used = np.zeros((gtb_c.shape[0],), dtype=bool)
                for bb, sc in zip(boxes_n, scores_n):
                    if gtb_c.shape[0] == 0:
                        all_scores[c].append(float(sc)); all_tp[c].append(0); all_fp[c].append(1); continue
                    xx1 = np.maximum(bb[0], gtb_c[:,0])
                    yy1 = np.maximum(bb[1], gtb_c[:,1])
                    xx2 = np.minimum(bb[2], gtb_c[:,2])
                    yy2 = np.minimum(bb[3], gtb_c[:,3])
                    inter = np.maximum(0., xx2-xx1) * np.maximum(0., yy2-yy1)
                    area1 = (bb[2]-bb[0])*(bb[3]-bb[1])
                    area2 = (gtb_c[:,2]-gtb_c[:,0])*(gtb_c[:,3]-gtb_c[:,1])
                    iou = inter / (area1 + area2 - inter + 1e-9)
                    j = int(np.argmax(iou))
                    if iou[j] >= iou_thresh and not used[j]:
                        used[j] = True
                        all_scores[c].append(float(sc)); all_tp[c].append(1); all_fp[c].append(0)
                        tp_ious[c].append(float(iou[j]))
                    else:
                        all_scores[c].append(float(sc)); all_tp[c].append(0); all_fp[c].append(1)

    def compute_ap(scores, tp, fp, n_gt):
        if n_gt == 0: return None
        if len(scores) == 0: return 0.0
        order = np.argsort(-np.asarray(scores))
        tp = np.asarray(tp, np.float32)[order]; fp = np.asarray(fp, np.float32)[order]
        tp_c = np.cumsum(tp); fp_c = np.cumsum(fp)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-6); rec = tp_c / float(n_gt)
        mrec = np.concatenate(([0.0], rec, [1.0])); mpre = np.concatenate(([1.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1): mpre[i-1] = max(mpre[i-1], mpre[i])
        return float(np.trapz(mpre, mrec))

    per_class_ap = []
    for c in range(num_classes):
        ap = compute_ap(all_scores[c], all_tp[c], all_fp[c], total_gt[c])
        per_class_ap.append(ap if ap is not None else np.nan)
    valid_aps = [a for a, n in zip(per_class_ap, total_gt) if n > 0 and not np.isnan(a)]
    mAP50 = float(np.mean(valid_aps)) if valid_aps else 0.0

    all_tp_ious = [v for lst in tp_ious for v in lst]
    mean_tp_iou = float(np.mean(all_tp_ious)) if all_tp_ious else 0.0
    per_class_mean_iou = [float(np.mean(lst)) if len(lst) else np.nan for lst in tp_ious]

    return {"mAP50": mAP50, "per_class_AP50": per_class_ap, "gt_per_class": total_gt,
            "mean_TP_IoU": mean_tp_iou, "per_class_mean_TP_IoU": per_class_mean_iou}

# -------------------- 评估（mask） -------------------- #
def _build_roi_stack(sel_xyxy, H, W):
    """基于归一化 bbox 在 (H,W) 网格上生成 M 个 ROI 掩码"""
    if sel_xyxy.shape[0] == 0:
        return np.zeros((H, W, 0), np.float32)
    ys = (np.arange(H, dtype=np.float32) + 0.5) / float(H)
    xs = (np.arange(W, dtype=np.float32) + 0.5) / float(W)
    Y = ys[:, None]  # (H,1)
    X = xs[None, :]  # (1,W)
    rois = []
    for (x1, y1, x2, y2) in sel_xyxy:
        cx, cy = (x1 + x2)/2.0, (y1 + y2)/2.0
        bw, bh = (x2 - x1), (y2 - y1)
        roi = ((np.abs(Y - cy) <= bh/2.0) & (np.abs(X - cx) <= bw/2.0)).astype(np.float32)
        rois.append(roi)
    return np.stack(rois, axis=-1)  # (H,W,M)

def evaluate_map50_mask_iou(model, dataset, num_classes,
                            score_thresh=0.0, iou_thresh=0.5, max_dets=300,
                            score_mode="auto", binarize_thresh=0.5, coeff_norm="none"):
    if score_mode == "auto":
        score_mode = "obj" if num_classes == 1 else "obj_x_cls"
    assert coeff_norm in ("none","l1")

    all_scores = [[] for _ in range(num_classes)]
    all_tp     = [[] for _ in range(num_classes)]
    all_fp     = [[] for _ in range(num_classes)]
    total_gt   = [0 for _ in range(num_classes)]

    for batch in dataset:
        x, y = batch
        pred = model(x, training=False)
        obj  = pred["obj"].numpy()        # (B,H,W,A,1)
        cls  = pred["cls"].numpy()        # (B,H,W,A,K)
        box  = pred["box"].numpy()        # (B,H,W,A,4)
        proto= pred["mask_proto"].numpy() # (B,H,W,P)
        coeff= pred["mask_coeff"].numpy() # (B,H,W,A,P)
        valid= y["valid_mask"].numpy()    # (B,H,W,1)

        gt_masks   = y["gt_masks"].numpy()          # (B,max_boxes,H,W)
        gt_classes = y["gt_classes"].numpy()        # (B,max_boxes,)
        gt_counts  = y["gt_counts"].numpy().reshape(-1)
        gt_masks_valid = y["gt_masks_valid"].numpy()# (B,max_boxes,)

        B = obj.shape[0]
        for b in range(B):
            vmask = valid[b, ..., 0] > 0.5             # (H,W)
            H, W, A = obj[b].shape[0], obj[b].shape[1], obj[b].shape[2]
            mask3 = np.broadcast_to(vmask[..., None], (H, W, A))

            obj_b = obj[b, ..., 0][mask3]              # (N,)
            box_b = box[b][mask3]                      # (N,4)
            cls_b = cls[b][mask3]                      # (N,K)
            coeff_b = coeff[b][mask3]                  # (N,P)
            if coeff_norm == "l1" and coeff_b.shape[0] > 0:
                coeff_b = coeff_b / (np.sum(np.abs(coeff_b), axis=-1, keepdims=True) + 1e-6)

            if box_b.shape[0] == 0:
                continue

            proto_b = proto[b]                         # (H,W,P)
            logits_hw_n = np.tensordot(proto_b, coeff_b.T, axes=[[2],[0]])  # (H,W,N)

            # GT
            n_gt = int(gt_counts[b])
            gtm   = gt_masks[b][:n_gt]                 # (n_gt,H,W)
            gtc   = gt_classes[b][:n_gt]
            gtm_v = gt_masks_valid[b][:n_gt]

            # 准备 NMS
            xyxy = boxes_cxcywh_to_xyxy(tf.constant(box_b)).numpy()  # (N,4) 归一化
            yxyx_all = boxes_xyxy_to_yxyx(tf.constant(xyxy))

            for c in range(num_classes):
                if score_mode == "obj":
                    scores = obj_b
                elif score_mode == "geo":
                    scores = np.sqrt(np.clip(obj_b, 1e-12, 1.0) * np.clip(cls_b[:, c], 1e-12, 1.0))
                else:
                    scores = obj_b * cls_b[:, c]

                keep_inds = np.where(scores >= score_thresh)[0]
                if keep_inds.size == 0:
                    continue

                boxes_c  = tf.gather(yxyx_all, keep_inds)                             # (K,4)
                scores_c = tf.gather(tf.constant(scores, dtype=tf.float32), keep_inds)
                logits_c = logits_hw_n[:, :, keep_inds]                               # (H,W,K)
                xyxy_c   = xyxy[keep_inds]                                            # (K,4)

                idx = tf.image.non_max_suppression(
                    boxes=boxes_c, scores=scores_c,
                    max_output_size=max_dets, iou_threshold=iou_thresh
                ).numpy()

                sel_scores = scores[keep_inds][idx]
                sel_logits = logits_c[:, :, idx]                                     # (H,W,M)
                sel_xyxy   = xyxy_c[idx]                                             # (M,4)

                # ---- 关键修正：ROI 裁剪 + logits->sigmoid->阈值 ----
                roi_stack = _build_roi_stack(sel_xyxy, H, W)                         # (H,W,M)
                if roi_stack.shape[-1] > 0:
                    sel_logits = sel_logits * roi_stack
                sel_probs = 1.0 / (1.0 + np.exp(-sel_logits))                        # sigmoid
                sel_masks_bin = (sel_probs >= binarize_thresh).astype(np.float32)    # (H,W,M)

                sel_gtm  = gtm[(gtc == c) & (gtm_v > 0.5)]
                total_gt[c] += sel_gtm.shape[0]

                used = np.zeros((sel_gtm.shape[0],), dtype=bool)
                for m in range(sel_masks_bin.shape[-1]):
                    pm = sel_masks_bin[..., m]  # (H,W)
                    if sel_gtm.shape[0] == 0:
                        all_scores[c].append(float(sel_scores[m])); all_tp[c].append(0); all_fp[c].append(1); continue
                    inter = np.sum(pm * sel_gtm, axis=(1,2))
                    area1 = np.sum(pm, axis=(0,1))
                    area2 = np.sum(sel_gtm, axis=(1,2))
                    iou = inter / (area1 + area2 - inter + 1e-9)
                    j = int(np.argmax(iou))
                    if iou[j] >= iou_thresh and not used[j]:
                        used[j] = True
                        all_scores[c].append(float(sel_scores[m])); all_tp[c].append(1); all_fp[c].append(0)
                    else:
                        all_scores[c].append(float(sel_scores[m])); all_tp[c].append(0); all_fp[c].append(1)

    def compute_ap(scores, tp, fp, n_gt):
        if n_gt == 0: return None
        if len(scores) == 0: return 0.0
        order = np.argsort(-np.asarray(scores))
        tp = np.asarray(tp, np.float32)[order]; fp = np.asarray(fp, np.float32)[order]
        tp_c = np.cumsum(tp); fp_c = np.cumsum(fp)
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-6); rec = tp_c / float(n_gt)
        mrec = np.concatenate(([0.0], rec, [1.0])); mpre = np.concatenate(([1.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1): mpre[i-1] = max(mpre[i-1], mpre[i])
        return float(np.trapz(mpre, mrec))

    per_class_ap = []
    for c in range(num_classes):
        ap = compute_ap(all_scores[c], all_tp[c], all_fp[c], total_gt[c])
        per_class_ap.append(ap if ap is not None else np.nan)
    valid_aps = [a for a, n in zip(per_class_ap, total_gt) if n > 0 and not np.isnan(a)]
    mAP50 = float(np.mean(valid_aps)) if valid_aps else 0.0

    return {"mAP50_mask": mAP50, "per_class_AP50_mask": per_class_ap, "gt_per_class_mask": total_gt}

# -------------------- 回调 -------------------- #
class ValMAPCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_ds, num_classes, score_thresh=0.0, iou_thresh=0.5, max_dets=300, score_mode="auto"):
        super().__init__()
        self.val_ds = val_ds; self.num_classes = num_classes
        self.score_thresh = score_thresh; self.iou_thresh = iou_thresh
        self.max_dets = max_dets; self.score_mode = score_mode

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        metrics = evaluate_map50_iou(
            self.model, self.val_ds, self.num_classes,
            score_thresh=self.score_thresh, iou_thresh=self.iou_thresh,
            max_dets=self.max_dets, score_mode=self.score_mode
        )
        mAP = metrics["mAP50"]; mIoU = metrics["mean_TP_IoU"]
        print(f"\n[Eval@Epoch {epoch+1}] mAP@0.5(bbox) = {mAP:.4f} | mean TP IoU@0.5(bbox) = {mIoU:.4f}")
        logs["val_map50"] = mAP; logs["val_mean_tp_iou"] = mIoU

class SegWeightScheduler(tf.keras.callbacks.Callback):
    """w_seg warmup + ramp：先 0，后线性到 target"""
    def __init__(self, warmup=0, ramp=0, target=0.0):
        super().__init__()
        self.warmup = int(max(0, warmup))
        self.ramp = int(max(0, ramp))
        self.target = float(max(0.0, target))

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup:
            self.model.w_seg = 0.0
        elif self.ramp <= 0:
            self.model.w_seg = self.target
        else:
            t = min(1.0, (epoch - self.warmup + 1) / max(1, self.ramp))
            self.model.w_seg = float(self.target * t)

# -------------------- 导出（COCO results） -------------------- #
def _mask_to_uncompressed_rle(mask_bin):
    # mask_bin: (H,W) 0/1，行优先
    h, w = mask_bin.shape
    arr = np.asfortranarray(mask_bin.astype(np.uint8))  # F-order
    v = arr.reshape(-1, order="F")
    counts = []
    last = 0
    cnt = 0
    for val in v:
        if val == last:
            cnt += 1
        else:
            counts.append(cnt)
            cnt = 1
            last = val
    counts.append(cnt)
    return {"size": [h, w], "counts": counts}

def export_coco_results(model, dataset, num_classes, output_json_path,
                        score_thresh=0.0, iou_thresh=0.5, max_dets=300, score_mode="auto",
                        binarize_thresh=0.5, category_offset=0, split_name="valid", coeff_norm="none"):
    import json as _json
    if score_mode == "auto":
        score_mode = "obj" if num_classes == 1 else "obj_x_cls"
    assert coeff_norm in ("none","l1")

    results = []
    image_seq = 0

    for batch in dataset:
        x, y = batch
        pred = model(x, training=False)
        obj  = pred["obj"].numpy()
        cls  = pred["cls"].numpy()
        box  = pred["box"].numpy()
        proto= pred["mask_proto"].numpy()
        coeff= pred["mask_coeff"].numpy()
        valid= y["valid_mask"].numpy()
        img_hw= x["img_hw"].numpy()

        B = obj.shape[0]
        for b in range(B):
            H_img, W_img = int(img_hw[b][0]), int(img_hw[b][1])
            vmask = valid[b, ..., 0] > 0.5
            H, W, A = obj[b].shape[0], obj[b].shape[1], obj[b].shape[2]
            mask3 = np.broadcast_to(vmask[..., None], (H, W, A))

            obj_b = obj[b, ..., 0][mask3]
            box_b = box[b][mask3]
            cls_b = cls[b][mask3]
            coeff_b = coeff[b][mask3]
            if coeff_norm == "l1" and coeff_b.shape[0] > 0:
                coeff_b = coeff_b / (np.sum(np.abs(coeff_b), axis=-1, keepdims=True) + 1e-6)
            if box_b.shape[0] == 0:
                image_seq += 1
                continue

            proto_b = proto[b]  # (H,W,P)
            logits_hw_n = np.tensordot(proto_b, coeff_b.T, axes=[[2],[0]])  # (H,W,N)

            xyxy = boxes_cxcywh_to_xyxy(tf.constant(box_b)).numpy()  # 归一化
            yxyx_all = boxes_xyxy_to_yxyx(tf.constant(xyxy))

            for c in range(num_classes):
                if score_mode == "obj":
                    scores = obj_b
                elif score_mode == "geo":
                    scores = np.sqrt(np.clip(obj_b, 1e-12, 1.0) * np.clip(cls_b[:, c], 1e-12, 1.0))
                else:
                    scores = obj_b * cls_b[:, c]

                keep_inds = np.where(scores >= score_thresh)[0]
                if keep_inds.size == 0:
                    continue
                boxes_c  = tf.gather(yxyx_all, keep_inds)
                scores_c = tf.gather(tf.constant(scores, dtype=tf.float32), keep_inds)
                logits_c = logits_hw_n[:, :, keep_inds]  # (H,W,K)
                xyxy_c   = xyxy[keep_inds]

                idx = tf.image.non_max_suppression(
                    boxes=boxes_c, scores=scores_c,
                    max_output_size=max_dets, iou_threshold=iou_thresh
                ).numpy()

                sel_xyxy = xyxy_c[idx]          # (M,4) 归一化
                sel_scores = scores[keep_inds][idx]
                sel_logits = logits_c[:, :, idx]         # (H,W,M)
                M = sel_xyxy.shape[0]
                if M == 0:
                    continue

                # ---- 关键修正：ROI 裁剪 + logits->sigmoid->阈值 ----
                roi_stack = _build_roi_stack(sel_xyxy, H, W)
                sel_logits = sel_logits * roi_stack
                sel_probs  = 1.0 / (1.0 + np.exp(-sel_logits))
                sel_masks_bin = (sel_probs >= binarize_thresh).astype(np.float32)  # (H,W,M)

                for m in range(M):
                    # bbox -> COCO 像素
                    x1, y1, x2, y2 = sel_xyxy[m]
                    x = float(x1 * W_img); y = float(y1 * H_img)
                    w_box = float((x2 - x1) * W_img); h_box = float((y2 - y1) * H_img)

                    # mask -> 上采样到原图尺寸 -> 未压缩 RLE
                    mask_bin = sel_masks_bin[..., m]  # (H,W)
                    mask_up = tf.image.resize(mask_bin[..., None], [H_img, W_img], method="nearest").numpy()[..., 0]
                    mask_up = (mask_up > 0.5).astype(np.uint8)
                    rle = _mask_to_uncompressed_rle(mask_up)

                    results.append({
                        "image_id": int(image_seq),  # 可替换为你的样本 key 映射
                        "category_id": int(c + category_offset),
                        "score": float(sel_scores[m]),
                        "bbox": [x, y, w_box, h_box],
                        "segmentation": rle
                    })
            image_seq += 1

    with open(output_json_path, "w", encoding="utf-8") as f:
        _json.dump(results, f)
    print(f"[Export] COCO results ({split_name}) saved to {output_json_path} with {len(results)} items")

# -------------------- 主流程 -------------------- #
def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train_npz", required=True)
    parser.add_argument("--valid_npz", required=True)
    parser.add_argument("--test_npz",  default="")
    parser.add_argument("--image_size", type=int, default=768)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_boxes", type=int, default=200)
    parser.add_argument("--save_dir", default="./ckpt_tf_dino_head")
    parser.add_argument("--seed", type=int, default=42)

    # 评估
    parser.add_argument("--score_thresh", type=float, default=0.0)
    parser.add_argument("--iou_thresh", type=float, default=0.5)
    parser.add_argument("--max_dets", type=int, default=300)
    parser.add_argument("--score_mode", type=str, default="auto",
                        choices=["auto","obj","obj_x_cls","geo"])

    # 训练
    parser.add_argument("--anchors_per_cell", type=int, default=3)
    parser.add_argument("--pos_radius", type=int, default=1)
    parser.add_argument("--obj_weight", type=float, default=1.0)
    parser.add_argument("--box_weight", type=float, default=2.0)
    parser.add_argument("--cls_weight", type=float, default=None,
                        help="分类损失权重；None => 单类0.0，多类1.0")

    # 分割
    parser.add_argument("--seg_weight", type=float, default=1.0, help="分割损失权重（0可关闭）")
    parser.add_argument("--num_protos", type=int, default=32, help="YOLACT-style prototype 个数")
    parser.add_argument("--mask_thresh", type=float, default=0.5, help="掩码二值化阈值（评估/导出）")
    parser.add_argument("--use_rgb", type=int, default=1, help="是否加载/使用原图 RGB（1/0）")
    parser.add_argument("--detach_seg", type=int, default=0, help="分割头是否从主干断梯度（1/0）")
    parser.add_argument("--coeff_norm", type=str, default="none", choices=["none","l1"], help="分割系数归一化方式")
    parser.add_argument("--max_seg_pos", type=int, default=128, help="分割损失中正样本子采样上限")

    # 分割权重调度
    parser.add_argument("--seg_warmup", type=int, default=0, help="前 warmup 个 epoch 关闭分割损失")
    parser.add_argument("--seg_ramp", type=int, default=0, help="随后 ramp 个 epoch 线性涨到 seg_target")
    parser.add_argument("--seg_target", type=float, default=None, help="分割损失最终目标权重；None=>用 seg_weight")

    # 导出
    parser.add_argument("--export_coco_json", type=str, default="", help="导出 COCO results 的路径（可选）")
    parser.add_argument("--export_split", type=str, default="valid", choices=["train","valid","test"], help="导出哪个分割")
    parser.add_argument("--category_offset", type=int, default=0, help="COCO results 类别 ID 偏移（如需1-based可设为1）")

    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    set_seed(args.seed)

    try: tf.config.optimizer.set_jit(False)
    except Exception: pass

    # 统一 W_max / 类别数
    t_w, t_k, _ = scan_npz_stats(args.train_npz, args.image_size, args.patch_size)
    v_w, v_k, _ = scan_npz_stats(args.valid_npz, args.image_size, args.patch_size)
    if args.test_npz:
        s_w, s_k, _ = scan_npz_stats(args.test_npz, args.image_size, args.patch_size)
    else:
        s_w, s_k = 0, t_k
    global_w = max(t_w, v_w, s_w)
    if not (t_k == v_k == s_k):
        raise ValueError(f"train/valid/test 类别数不一致: {t_k}, {v_k}, {s_k}")
    num_classes = t_k

    # 单类默认不算分类损失
    if args.cls_weight is None:
        args.cls_weight = 0.0 if num_classes == 1 else 1.0

    use_rgb_flag = str2bool(args.use_rgb)
    detach_seg_flag = str2bool(args.detach_seg)

    # 数据集
    train_ds, meta_tr = build_dataset(args.train_npz, args.image_size, args.patch_size,
                                      batch_size=args.batch_size, shuffle=True,  max_boxes=args.max_boxes,
                                      w_max_override=global_w, num_classes_override=num_classes,
                                      anchors_per_cell=args.anchors_per_cell, pos_radius=args.pos_radius,
                                      use_rgb=use_rgb_flag)
    valid_ds, meta_va = build_dataset(args.valid_npz, args.image_size, args.patch_size,
                                      batch_size=args.batch_size, shuffle=False, max_boxes=args.max_boxes,
                                      w_max_override=global_w, num_classes_override=num_classes,
                                      anchors_per_cell=args.anchors_per_cell, pos_radius=args.pos_radius,
                                      use_rgb=use_rgb_flag)
    print(f"[Data] H={meta_tr['H']}  W_max={meta_tr['W_max']}  C={meta_tr['C']}  A={meta_tr['A']}  K={num_classes}  use_rgb={use_rgb_flag}")

    # 模型
    model = DinoGridDetector(num_classes=num_classes,
                             anchors_per_cell=args.anchors_per_cell,
                             w_obj=args.obj_weight, w_cls=args.cls_weight, w_box=args.box_weight,
                             w_seg=args.seg_weight, num_protos=args.num_protos,
                             use_rgb=use_rgb_flag, detach_seg=detach_seg_flag,
                             coeff_norm=args.coeff_norm, max_seg_pos=args.max_seg_pos)
    dummy_feats = tf.zeros((1, meta_tr["H"], meta_tr["W_max"], meta_tr["C"]), tf.float32)
    dummy_rgb  = tf.zeros((1, meta_tr["H"], meta_tr["W_max"], 3), tf.float32)
    dummy_mask = tf.ones((1, meta_tr["H"], meta_tr["W_max"], 1), tf.float32)
    _ = model({"feats": dummy_feats, "rgb": dummy_rgb, "mask": dummy_mask, "img_hw": tf.constant([1,1,3], tf.int32)}, training=False)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr), jit_compile=False)

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(args.save_dir, "best.weights.h5"),
        monitor="val_loss", mode="min", save_best_only=True,
        save_weights_only=True, verbose=1
    )
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    eval_cb = ValMAPCallback(valid_ds, num_classes,
                             score_thresh=args.score_thresh, iou_thresh=args.iou_thresh,
                             max_dets=args.max_dets, score_mode=args.score_mode)

    callbacks = [ckpt, es, eval_cb]

    # 分割权重调度（可选）
    seg_target = args.seg_target if args.seg_target is not None else args.seg_weight
    if args.seg_warmup > 0 or args.seg_ramp > 0:
        callbacks.append(SegWeightScheduler(warmup=args.seg_warmup, ramp=args.seg_ramp, target=seg_target))
        print(f"[SegScheduler] warmup={args.seg_warmup} ramp={args.seg_ramp} target={seg_target}")

    model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs, callbacks=callbacks)

    # ---- 验证集评估 ----
    print("\n[Eval] valid set @ IoU=0.5 (bbox)")
    eval_valid = evaluate_map50_iou(model, valid_ds, num_classes,
                                    score_thresh=args.score_thresh, iou_thresh=args.iou_thresh,
                                    max_dets=args.max_dets, score_mode=args.score_mode)
    print(f"mAP@0.5(bbox)={eval_valid['mAP50']:.4f}  mean_TP_IoU@0.5(bbox)={eval_valid['mean_TP_IoU']:.4f}  "
          f"per-class AP={eval_valid['per_class_AP50']}  gt={eval_valid['gt_per_class']}")

    print("\n[Eval] valid set @ IoU=0.5 (mask)")
    eval_valid_mask = evaluate_map50_mask_iou(model, valid_ds, num_classes,
                                              score_thresh=args.score_thresh, iou_thresh=args.iou_thresh,
                                              max_dets=args.max_dets, score_mode=args.score_mode,
                                              binarize_thresh=args.mask_thresh, coeff_norm=args.coeff_norm)
    print(f"mAP@0.5(mask)={eval_valid_mask['mAP50_mask']:.4f}  per-class AP={eval_valid_mask['per_class_AP50_mask']}  "
          f"gt={eval_valid_mask['gt_per_class_mask']}")

    # ---- 测试集（可选）----
    if args.test_npz:
        test_ds, _ = build_dataset(args.test_npz, args.image_size, args.patch_size,
                                   batch_size=args.batch_size, shuffle=False, max_boxes=args.max_boxes,
                                   w_max_override=global_w, num_classes_override=num_classes,
                                   anchors_per_cell=args.anchors_per_cell, pos_radius=args.pos_radius,
                                   use_rgb=use_rgb_flag)
        print("\n[Eval] test set @ IoU=0.5 (bbox)")
        eval_test = evaluate_map50_iou(model, test_ds, num_classes,
                                       score_thresh=args.score_thresh, iou_thresh=args.iou_thresh,
                                       max_dets=args.max_dets, score_mode=args.score_mode)
        print(f"mAP@0.5(bbox)={eval_test['mAP50']:.4f}  mean_TP_IoU@0.5(bbox)={eval_test['mean_TP_IoU']:.4f}  "
              f"per-class AP={eval_test['per_class_AP50']}  gt={eval_test['gt_per_class']}")

        print("\n[Eval] test set @ IoU=0.5 (mask)")
        eval_test_mask = evaluate_map50_mask_iou(model, test_ds, num_classes,
                                                 score_thresh=args.score_thresh, iou_thresh=args.iou_thresh,
                                                 max_dets=args.max_dets, score_mode=args.score_mode,
                                                 binarize_thresh=args.mask_thresh, coeff_norm=args.coeff_norm)
        print(f"mAP@0.5(mask)={eval_test_mask['mAP50_mask']:.4f}  per-class AP={eval_test_mask['per_class_AP50_mask']}  "
              f"gt={eval_test_mask['gt_per_class_mask']}")

    # ---- 导出 COCO results（可选）----
    if args.export_coco_json:
        if args.export_split == "train":
            export_ds = train_ds
        elif args.export_split == "test" and args.test_npz:
            export_ds, _ = build_dataset(args.test_npz, args.image_size, args.patch_size,
                                         batch_size=args.batch_size, shuffle=False, max_boxes=args.max_boxes,
                                         w_max_override=global_w, num_classes_override=num_classes,
                                         anchors_per_cell=args.anchors_per_cell, pos_radius=args.pos_radius,
                                         use_rgb=use_rgb_flag)
        else:
            export_ds = valid_ds
        export_coco_results(model, export_ds, num_classes, args.export_coco_json,
                            score_thresh=args.score_thresh, iou_thresh=args.iou_thresh, max_dets=args.max_dets,
                            score_mode=args.score_mode, binarize_thresh=args.mask_thresh,
                            category_offset=args.category_offset, split_name=args.export_split,
                            coeff_norm=args.coeff_norm)

    # ---- 保存权重 ----
    model.save_weights(os.path.join(args.save_dir, "final.weights.h5"))
    print(f"\n[Done] weights saved to {args.save_dir}")

if __name__ == "__main__":
    main()
