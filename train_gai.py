# -*- coding: utf-8 -*-
"""
train_gai.py
用 DINO 特征 (HW, C) 作为 backbone 输出，训练检测/分割/分类三任务的头部。
- 检测: per-patch anchor (obj, cls, box)
- 分割: 语义分割(前景/背景)，上采样到像素级
- 分类: per-object类别(检测分支已含)，可选整图分类头
评估: mIoU(分割) + mAP@0.5(检测)
CUDA_VISIBLE_DEVICES=3 python train_gai.py \
  --train_npz '/home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/train_dino_dataset.npz' \
  --valid_npz '/home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/valid_dino_dataset.npz' \
  --image_size 768 \
  --patch_size 16 \
  --epochs 5 \
  --lr 1e-3 \
  --augment


"""

import os, io, json, math, argparse
import numpy as np
import tensorflow as tf
import cv2
from tqdm import tqdm

# ----------------------------- 基础工具 -----------------------------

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
        # 兜底保证字段存在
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
            # polygon only
            xs = vals[0::2]; ys = vals[1::2]
            poly = []
            for x, y in zip(xs, ys):
                poly += [float(np.clip(x*W0, 0, W0-1)), float(np.clip(y*H0, 0, H0-1))]
            # bbox from polygon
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
    """把 COCO 风格标注从原图尺寸缩放到 new_h/new_w 下."""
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
    """把实例 polygon 并为二值语义 mask。"""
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

def box_xywh_to_xyxy(box):
    x,y,w,h = box
    return np.array([x, y, x+w, y+h], dtype=np.float32)

def bbox_iou_xyxy(a, b):
    """a: [N,4], b:[M,4] in xyxy."""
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

# ----------------------------- 数据集 -----------------------------

class DinoNPZDataset:
    """
    从 *_dino_dataset.npz 读取样本, 输出:
      feats_2d: (Hp, Wp, C)
      targets: dict{obj, cls, box, seg_mask}
    说明: 为了简洁可靠，默认 batch_size=1；如要多样本，请按 Wp 分桶组 batch。
    """
    def __init__(self, npz_path, image_size=768, patch_size=16, num_classes=1, augment=False):
        self.data = np.load(npz_path, allow_pickle=False)
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.augment = augment

        # 解析样本列表
        self.keys = sorted([k[:-9] for k in self.data.files if k.endswith("_features")])  # 去掉 "_features"
        # 若数据较大，可按需切分

    def __len__(self):
        return len(self.keys)

    def _one_sample(self, key):
        feats = self.data[f"{key}_features"]              # (HW, C)
        H0, W0, _ = self.data[f"{key}_image_hw"]          # 原图尺寸
        label_bytes = self.data[f"{key}_label_bytes"]

        # 还原 2D 网格
        new_h, new_w, Hp, Wp = resize_rule(H0, W0, self.image_size, self.patch_size)
        C = feats.shape[-1]
        feats2d = feats.reshape(Hp, Wp, C).astype(np.float32)

        # 解析并缩放标注
        jd0  = decode_label_bytes(label_bytes, H0, W0)
        jd   = scale_anns_to_resized(jd0, new_h, new_w, H0, W0)
        anns = jd["anns"]

        # 构造语义分割 mask（前景并集）
        seg_mask = rasterize_union_mask(new_h, new_w, anns).astype(np.float32)  # (H',W') 0/1

        # 构造检测标签 (per-cell)
        stride = self.patch_size
        obj = np.zeros((Hp, Wp, 1), dtype=np.float32)
        cls = np.zeros((Hp, Wp, self.num_classes), dtype=np.float32)
        box = np.zeros((Hp, Wp, 4), dtype=np.float32)  # (tx,ty,tw,th) 以 cell 为单位的归一化

        # 为每个 cell 记录“所选 GT”的最近距离
        best_dist = np.ones((Hp, Wp), dtype=np.float32) * 1e9

        for a in anns:
            cid = int(a.get("category_id", 0))
            if "bbox" not in a:  # 没有框时，用 polygon 外接框
                if a.get("segmentation"):
                    xs = a["segmentation"][0][0::2]; ys = a["segmentation"][0][1::2]
                    x1,x2 = min(xs), max(xs); y1,y2 = min(ys), max(ys)
                    bb = [x1, y1, x2-x1, y2-y1]
                else:
                    continue
            else:
                bb = a["bbox"]
            x,y,w,h = bb
            cx, cy = x + 0.5*w, y + 0.5*h
            gi, gj = int(cy // stride), int(cx // stride)   # cell 行列
            if gi < 0 or gj < 0 or gi >= Hp or gj >= Wp:
                continue

            # 距离 cell 中心
            dcx = abs(cx - (gj + 0.5)*stride)
            dcy = abs(cy - (gi + 0.5)*stride)
            dist = dcx + dcy
            if dist < best_dist[gi, gj]:
                best_dist[gi, gj] = dist
                obj[gi, gj, 0] = 1.0
                cls[gi, gj, :] = 0.0
                cid = min(cid, self.num_classes-1)
                cls[gi, gj, cid] = 1.0
                # 以 cell 为坐标系的参数（0~1 左右）
                tx = (cx/stride) - gj
                ty = (cy/stride) - gi
                tw = w/stride
                th = h/stride
                box[gi, gj, :] = np.array([tx, ty, tw, th], dtype=np.float32)

        return feats2d, obj, cls, box, seg_mask, (Hp, Wp, new_h, new_w, stride)

    def generator(self):
        for key in self.keys:
            feats2d, obj, cls, box, seg_mask, aux = self._one_sample(key)

            # 数据增强(可选)：这里只给出简单翻转示例
            if self.augment and np.random.rand() < 0.5:
                feats2d = feats2d[:, ::-1, :]
                obj  = obj[:, ::-1, :]
                cls  = cls[:, ::-1, :]
                box  = box[:, ::-1, :]
                # 翻转 box 的 tx
                box[..., 0] = 1.0 - box[..., 0]
                seg_mask = seg_mask[:, ::-1]

            yield feats2d, obj, cls, box, seg_mask, aux

# ----------------------------- 模型（Head） -----------------------------

class PatchAnchorHead(tf.keras.Model):
    """
    输入: (B, Hp, Wp, C)
    输出:
      det_obj: (B, Hp, Wp, 1)
      det_cls: (B, Hp, Wp, K)
      det_box: (B, Hp, Wp, 4)  # (tx,ty,tw,th), 单位为 cell
      seg_logit: (B, H', W', 1)  # 语义分割(前景)
    """
    def __init__(self, num_classes=1, patch_size=16, seg_ups=4, ch=256, **kw):
        super().__init__(**kw)
        self.num_classes = num_classes
        self.patch_size = patch_size
        # shared stem
        self.stem = tf.keras.Sequential([
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu")
        ])
        # detection heads
        self.head_det = tf.keras.Sequential([
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(ch, 3, padding="same", activation="relu"),
        ])
        self.det_obj = tf.keras.layers.Conv2D(1, 1, padding="same", activation=None, name="det_obj")
        self.det_cls = tf.keras.layers.Conv2D(num_classes, 1, padding="same", activation=None, name="det_cls")
        self.det_box = tf.keras.layers.Conv2D(4, 1, padding="same", activation=None, name="det_box")

        # segmentation head (upsample: 2x, 2x, 2x, 2x -> 总计 16x; 对应 patch_size=16)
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
        # x: (B, Hp, Wp, C)
        s = self.stem(x)
        d = self.head_det(s)
        det_obj = self.det_obj(d)
        det_cls = self.det_cls(d)
        det_box = self.det_box(d)
        seg_logit = self.head_seg(s)  # (B, Hp*16, Wp*16, 1) if patch_size=16
        return det_obj, det_cls, det_box, seg_logit

# ----------------------------- 损失与指标 -----------------------------

def sigmoid_focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    """
    y_true, y_pred: logits 之前/之后? 这里 y_pred 是 logits，内部做 sigmoid
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    p = tf.nn.sigmoid(y_pred)
    ce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=y_pred)
    p_t = y_true*p + (1-y_true)*(1-p)
    loss = ce * ((1-p_t)**gamma)
    if alpha is not None:
        alpha_t = y_true*alpha + (1-y_true)*(1-alpha)
        loss *= alpha_t
    return tf.reduce_mean(loss)

def iou_loss_xywh(pred, target):
    """
    pred/target: (..., 4) as (cx,cy,w,h) in pixels; 返回 1-IOU
    """
    px,py,pw,ph = tf.unstack(pred, axis=-1)
    tx,ty,tw,th = tf.unstack(target, axis=-1)
    pa = tf.stack([px-pw/2, py-ph/2, px+pw/2, py+ph/2], axis=-1)
    ta = tf.stack([tx-tw/2, ty-th/2, tx+tw/2, ty+th/2], axis=-1)

    x1 = tf.maximum(pa[...,0], ta[...,0]); y1 = tf.maximum(pa[...,1], ta[...,1])
    x2 = tf.minimum(pa[...,2], ta[...,2]); y2 = tf.minimum(pa[...,3], ta[...,3])
    inter = tf.maximum(0.0, x2-x1) * tf.maximum(0.0, y2-y1)
    area_p = tf.maximum(0.0, pw) * tf.maximum(0.0, ph)
    area_t = tf.maximum(0.0, tw) * tf.maximum(0.0, th)
    union = area_p + area_t - inter + 1e-6
    iou = inter / union
    return tf.reduce_mean(1.0 - iou)

def bce_dice_loss(logits, y_true):
    y_true = tf.cast(y_true, tf.float32)
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits)
    bce = tf.reduce_mean(bce)
    probs = tf.nn.sigmoid(logits)
    inter = tf.reduce_sum(probs * y_true)
    denom = tf.reduce_sum(probs) + tf.reduce_sum(y_true) + 1e-6
    dice = 1.0 - 2.0*inter/denom
    return bce + dice

# ----------------------------- 训练与评估 -----------------------------

class Trainer:
    def __init__(self, num_classes=1, patch_size=16, image_size=768, lr=1e-3):
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.image_size = image_size
        self.model = PatchAnchorHead(num_classes=num_classes, patch_size=patch_size)
        self.opt = tf.keras.optimizers.Adam(learning_rate=lr)

    @staticmethod
    def decode_boxes(det_box, stride, Hp, Wp):
        """
        det_box: (Hp, Wp, 4) logits/线性值 -> (cx,cy,w,h) in pixels
        """
        tx,ty,tw,th = tf.unstack(det_box, axis=-1)
        grid_y = tf.reshape(tf.range(Hp, dtype=tf.float32), (-1,1))
        grid_x = tf.reshape(tf.range(Wp, dtype=tf.float32), (1,-1))
        gx = tf.tile(grid_x, [Hp,1]); gy = tf.tile(grid_y, [1,Wp])
        cx = (tf.sigmoid(tx) + gx) * stride
        cy = (tf.sigmoid(ty) + gy) * stride
        # 限制宽高：>0，近似到 [0.1, 4]*stride
        w = tf.maximum(0.1, tf.nn.softplus(tw)) * stride
        h = tf.maximum(0.1, tf.nn.softplus(th)) * stride
        return tf.stack([cx, cy, w, h], axis=-1)

    def train_step(self, feats2d, obj_t, cls_t, box_t, seg_mask, aux):
        """
        单样本（batch=1）训练步。aux=(Hp,Wp,new_h,new_w,stride)
        """
        Hp, Wp, new_h, new_w, stride = [int(x) for x in aux]
        feats2d = tf.expand_dims(tf.convert_to_tensor(feats2d), 0)  # (1,Hp,Wp,C)
        obj_t = tf.expand_dims(tf.convert_to_tensor(obj_t), 0)
        cls_t = tf.expand_dims(tf.convert_to_tensor(cls_t), 0)
        box_t = tf.expand_dims(tf.convert_to_tensor(box_t), 0)
        # seg_mask = tf.expand_dims(tf.convert_to_tensor(seg_mask), (0,-1))  # (1,H',W',1)
        seg_mask = tf.convert_to_tensor(seg_mask)[None, ..., None]


        with tf.GradientTape() as tape:
            det_obj, det_cls, det_box, seg_logit = self.model(feats2d, training=True)

            # 检测损失
            loss_obj = sigmoid_focal_loss(obj_t, det_obj)
            loss_cls = sigmoid_focal_loss(cls_t, det_cls)

            # 只在正样本位置计算 box IoU loss
            pos = tf.squeeze(obj_t, axis=[0, -1]) > 0.5
            if tf.reduce_any(pos):
                # decode to absolute pixels
                pred_abs = self.decode_boxes(det_box[0], stride, Hp, Wp)  # (Hp,Wp,4)
                tx,ty,tw,th = tf.unstack(box_t[0], axis=-1)
                gx = tf.reshape(tf.range(Wp, dtype=tf.float32), (1,-1))
                gy = tf.reshape(tf.range(Hp, dtype=tf.float32), (-1,1))
                cx = (tx + gx) * stride
                cy = (ty + gy) * stride
                w  = tw * stride
                h  = th * stride
                gt_abs = tf.stack([cx, cy, w, h], axis=-1)

                pred_p = tf.boolean_mask(pred_abs, pos)
                gt_p   = tf.boolean_mask(gt_abs, pos)
                loss_box = iou_loss_xywh(pred_p, gt_p)
            else:
                loss_box = 0.0

            # 分割损失
            loss_seg = bce_dice_loss(seg_logit, seg_mask)

            loss = loss_obj + loss_cls + loss_box + loss_seg

        vars = self.model.trainable_variables
        grads = tape.gradient(loss, vars)
        self.opt.apply_gradients(zip(grads, vars))

        return {
            "loss": float(loss.numpy()),
            "loss_obj": float(tf.cast(loss_obj, tf.float32).numpy()),
            "loss_cls": float(tf.cast(loss_cls, tf.float32).numpy()),
            "loss_box": float(tf.cast(loss_box, tf.float32).numpy()),
            "loss_seg": float(tf.cast(loss_seg, tf.float32).numpy())
        }

# ----------------------------- 验证（mIoU + mAP@0.5） -----------------------------

class ValEvaluator:
    def __init__(self, trainer, iou_thr=0.5, conf_thr=0.05, nms_iou=0.5, max_det=300):
        self.trainer = trainer
        self.iou_thr = iou_thr
        self.conf_thr = conf_thr
        self.nms_iou = nms_iou
        self.max_det = max_det

    @staticmethod
    def _pixel_ap(prob_map, gt_bin):
        """
        计算单张图的像素级 AP（用于 seg_map）。
        prob_map: (H,W) in [0,1]
        gt_bin  : (H,W) in {0,1}
        返回 float AP；若该图没有正像素（前景）则返回 None（不计入平均）。
        """
        y = gt_bin.reshape(-1).astype(np.uint8)
        s = prob_map.reshape(-1).astype(np.float32)
        pos = int(y.sum())
        if pos == 0:
            return None  # 没有正样本，跳过这张图

        # 按分数降序排序
        order = np.argsort(-s, kind='mergesort')
        y_sorted = y[order]

        # 累积 TP/FP
        tp = np.cumsum(y_sorted, dtype=np.float64)
        fp = np.cumsum(1 - y_sorted, dtype=np.float64)

        # P-R 曲线
        recall = tp / (pos + 1e-12)
        precision = tp / np.maximum(1.0, tp + fp)

        # 常规插值积分（与检测 AP 计算方式一致）
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0]))
        for i in range(mpre.size - 2, -1, -1):
            if mpre[i] < mpre[i+1]:
                mpre[i] = mpre[i+1]
        ap = np.sum((mrec[1:] - mrec[:-1]) * mpre[1:])
        return float(ap)

    def _predict_single(self, feats2d, aux):
        Hp, Wp, new_h, new_w, stride = [int(x) for x in aux]
        x = tf.expand_dims(tf.convert_to_tensor(feats2d), 0)
        det_obj, det_cls, det_box, seg_logit = self.trainer.model(x, training=False)
        # seg
        seg_prob = tf.nn.sigmoid(seg_logit[0]).numpy()[:,:,0]  # (H',W')

        # decode detection
        obj = tf.nn.sigmoid(det_obj[0])[:,:,0]  # (Hp,Wp)
        cls = tf.nn.sigmoid(det_cls[0])         # (Hp,Wp,K)
        score_map = obj[...,None] * cls         # (Hp,Wp,K)
        Hp_, Wp_, K = score_map.shape
        boxes_abs = self.trainer.decode_boxes(det_box[0], stride, Hp, Wp)  # (Hp,Wp,4) in pixels(cx,cy,w,h)

        # flatten
        scores = tf.reshape(score_map, (-1,)).numpy()
        order = np.argsort(-scores)
        ys, xs, ks = np.unravel_index(order, (Hp_, Wp_, K))
        keep = scores[order] > self.conf_thr
        ys, xs, ks = ys[keep], xs[keep], ks[keep]
        if ys.size == 0:
            return [], [], seg_prob

        boxes_cxcywh = boxes_abs.numpy()[ys, xs, :]
        # to xyxy
        xyxy = np.zeros_like(boxes_cxcywh)
        xyxy[:,0] = boxes_cxcywh[:,0] - boxes_cxcywh[:,2]/2
        xyxy[:,1] = boxes_cxcywh[:,1] - boxes_cxcywh[:,3]/2
        xyxy[:,2] = boxes_cxcywh[:,0] + boxes_cxcywh[:,2]/2
        xyxy[:,3] = boxes_cxcywh[:,1] + boxes_cxcywh[:,3]/2
        scores_sorted = scores[order][keep]

        # NMS
        sel = tf.image.non_max_suppression(
            boxes=tf.convert_to_tensor(xyxy, dtype=tf.float32),
            scores=tf.convert_to_tensor(scores_sorted, dtype=tf.float32),
            max_output_size=self.max_det,
            iou_threshold=self.nms_iou
        ).numpy()
        xyxy = xyxy[sel]; scores_sorted = scores_sorted[sel]
        return xyxy, scores_sorted, seg_prob

    def evaluate(self, dataset):
        # segmentation: mIoU（像素级）
        iou_list = []
        # segmentation: mAP（像素级 AP，seg_map）  # NEW(seg_map)
        seg_ap_list = []  # NEW(seg_map)

        # detection: AP@0.5 与 TP 的 IoU（均值）
        all_scores = []
        all_matches = []
        num_gt_all = 0
        det_iou_tp = []

        for feats2d, obj, cls, box, seg_mask, aux in dataset.generator():
            xyxy_pred, scores_pred, seg_prob = self._predict_single(feats2d, aux)
            Hp, Wp, new_h, new_w, stride = [int(x) for x in aux]

            # ---- segmentation mIoU ----
            seg_bin = (seg_prob >= 0.5).astype(np.uint8)
            gt_bin = seg_mask.astype(np.uint8)
            inter = (seg_bin & gt_bin).sum()
            union = (seg_bin | gt_bin).sum() + 1e-6
            iou_list.append(inter/union)

            # ---- segmentation pixel-AP（加入 seg_map） ----  # NEW(seg_map)
            ap_pix = self._pixel_ap(seg_prob, gt_bin)
            if ap_pix is not None:
                seg_ap_list.append(ap_pix)

            # ---- build GT boxes from per-cell targets（与你原来一致）----
            gt_xyxy = []
            for gi in range(Hp):
                for gj in range(Wp):
                    if obj[gi, gj, 0] > 0.5:
                        tx, ty, tw, th = box[gi, gj, :]
                        cx = (tx + gj) * stride; cy = (ty + gi) * stride
                        w  = tw * stride;       h  = th * stride
                        gt_xyxy.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
            gt_xyxy = np.array(gt_xyxy, dtype=np.float32)
            num_gt_all += len(gt_xyxy)

            # ---- detection AP@0.5 & TP IoU 统计 ----
            if len(xyxy_pred) == 0:
                # 没有预测就跳过（不注入 score=0 的伪预测）
                continue

            if len(gt_xyxy) == 0:
                all_scores += list(scores_pred)
                all_matches += [0 for _ in range(len(scores_pred))]
                continue

            ious = bbox_iou_xyxy(xyxy_pred.astype(np.float32), gt_xyxy.astype(np.float32))
            taken_gt = set()
            for i in range(len(scores_pred)):
                j = int(np.argmax(ious[i]))
                iou = float(ious[i, j])
                all_scores.append(float(scores_pred[i]))
                if iou >= self.iou_thr and j not in taken_gt:
                    all_matches.append(1)
                    det_iou_tp.append(iou)
                    taken_gt.add(j)
                else:
                    all_matches.append(0)

        # --- 汇总 ---
        # segmentation mIoU
        miou = float(np.mean(iou_list)) if iou_list else 0.0
        # segmentation mAP（像素级）
        seg_map = float(np.mean(seg_ap_list)) if seg_ap_list else 0.0  # NEW(seg_map)

        # detection AP@0.5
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
            for i in range(len(precision)-2, -1, -1):
                precision[i] = max(precision[i], precision[i+1])
            map50 = 0.0
            rec_points = np.concatenate(([0.0], recall, [1.0]))
            prec_points = np.concatenate(([1.0], precision, [0.0]))
            for i in range(len(rec_points)-1):
                map50 += (rec_points[i+1]-rec_points[i]) * prec_points[i+1]
            map50 = float(map50)

        # detection mean IoU over TP
        det_iou = float(np.mean(det_iou_tp)) if det_iou_tp else 0.0

        return miou, map50, det_iou, seg_map  # NEW: 返回 seg_map


# ----------------------------- 实用：推断类别数 -----------------------------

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
    return max_cid + 1  # 假设类别从0开始

# ----------------------------- 主训练循环 -----------------------------

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--train_npz", required=True)
    ap.add_argument("--valid_npz", required=True)
    ap.add_argument("--image_size", type=int, default=768)
    ap.add_argument("--patch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=64)  # 建议=1，避免不同宽度图像无法同batch
    ap.add_argument("--num_classes", type=int, default=-1, help="<=0 时自动推断")
    ap.add_argument("--augment", action="store_true")
    args = ap.parse_args()

    if args.num_classes <= 0:
        args.num_classes = infer_num_classes(args.train_npz)
        print(f"[Info] 自动推断 num_classes = {args.num_classes}")

    train_ds = DinoNPZDataset(args.train_npz, image_size=args.image_size,
                              patch_size=args.patch_size, num_classes=args.num_classes,
                              augment=args.augment)
    valid_ds = DinoNPZDataset(args.valid_npz, image_size=args.image_size,
                              patch_size=args.patch_size, num_classes=args.num_classes,
                              augment=False)

    trainer = Trainer(num_classes=args.num_classes, patch_size=args.patch_size,
                      image_size=args.image_size, lr=args.lr)
    evaluator = ValEvaluator(trainer)

    # ---------- 训练 ----------
    global_step = 0
    for ep in range(1, args.epochs+1):
        logs = []
        pbar = tqdm(train_ds.generator(), total=len(train_ds), desc=f"Epoch {ep}/{args.epochs}")
        for feats2d, obj, cls, box, seg_mask, aux in pbar:
            out = trainer.train_step(feats2d, obj, cls, box, seg_mask, aux)
            logs.append(out)
            pbar.set_postfix({k: f"{np.mean([d[k] for d in logs]):.4f}" for k in out.keys()})


        # ---------- 验证 ----------
        miou, map50, diou, seg_map = evaluator.evaluate(valid_ds)
        print(f"\n[Valid] Seg mIoU={miou:.4f} | Seg mAP(pixels)={seg_map:.4f} | Det mAP@0.5={map50:.4f} | Det mean IoU(TP)={diou:.4f}\n")

    trainer.model.save("patch_head_tf.keras", save_format="keras")
    print("Saved full keras model -> patch_head_tf.keras")

if __name__ == "__main__":
    main()
