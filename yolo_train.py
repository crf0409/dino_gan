# -*- coding: utf-8 -*-
"""
TensorFlow 2.17
YOLO 主导 + DINOv3 作为 Cross-Attention 的 K/V（Queries 来自 RGB 网格特征）。
读取 NPZ（含 JPEG 原图、YOLO txt、DINO 预提特征）。

与原版区别：
- Backbone 不再直接拼接 DINO+RGB；而是以 YOLO 风格的卷积网格作为主干，
  用 Multi-Head Cross-Attention (Q=RGB tokens, K/V=DINO tokens) 进行引导；
- 支持 anchors_per_cell 个锚；损失依然是 obj（focal）+ cls（BCE）+ box（GIoU）；
- 仍按 patch 网格 (H=W_img/patch, W=W_max) 对齐，右侧 padding 用 valid_mask 屏蔽。

NPZ 键：
  {key}_features     : float16 (HW, C)
  {key}_image_jpeg   : uint8  (N,)
  {key}_image_hw     : int32  [H, W, C]
  {key}_label_bytes  : uint8  (N,)

示例：
python yolo_train.py \
  --train_npz "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_tifton_citra_all/peanut_tifton_citra_all/train_dino_dataset.npz" \
  --valid_npz "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_tifton_citra_all/peanut_tifton_citra_all/valid_dino_dataset.npz" \
  --image_size 768 --patch_size 16 --batch_size 8 --epochs 30 --lr 1e-3 \
  --anchors_per_cell 1 --pos_radius 1 --score_mode auto --score_thresh 0.0 --cls_weight 0 \
  --attn_heads 4 --attn_dim 64 --attn_dropout 0.0 --fuse "concat"
"""

import os
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import argparse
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
        lab = parse_yolo_txt(decode_label_bytes(data[f"{k}_label_bytes"]))
        if lab.size:
            cls_max = max(cls_max, int(lab[:, 0].max()))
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

def make_generator(npz_path, names, image_size, patch_size, w_max, num_classes,
                   anchors_per_cell=3, max_boxes=200, prefer_small=True, pos_radius=1):
    """
    x: feats(H,W_max,C), rgb(H,W_max,3), mask(H,W_max,1)
    y: obj(H,W_max,A,1), cls(H,W_max,A,K), box(H,W_max,A,4), valid_mask(H,W_max,1),
       gt_boxes(max_boxes,4), gt_classes(max_boxes,), gt_counts(1,)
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

        # decode rgb -> (h,w,3)
        rgb = _decode_and_downsample_rgb(data, k, h, w).astype(np.float32)

        # pad 到 w_max
        pad_w = w_max - w
        if pad_w > 0:
            feats = np.pad(feats, ((0,0),(0,pad_w),(0,0)), mode="constant")
            rgb   = np.pad(rgb,   ((0,0),(0,pad_w),(0,0)), mode="constant")
        valid_mask = np.zeros((h, w_max, 1), np.float32)
        valid_mask[:, :w, 0] = 1.

        # 标签
        raw = parse_yolo_txt(decode_label_bytes(data[f"{k}_label_bytes"]))
        if raw.shape[0] > 0:
            gt_classes = raw[:, 0].astype(np.int32)
            gt_boxes   = raw[:, 1:5].astype(np.float32)  # cx,cy,w,h
        else:
            gt_classes = np.zeros((0,), np.int32)
            gt_boxes   = np.zeros((0,4), np.float32)

        # 监督张量
        obj = np.zeros((h, w_max, A, 1), np.float32)
        cls = np.zeros((h, w_max, A, K), np.float32)
        box = np.zeros((h, w_max, A, 4), np.float32)

        if gt_boxes.shape[0] > 0:
            yi = np.clip((gt_boxes[:,1]*h).astype(np.int32), 0, h-1)
            xi = np.clip((gt_boxes[:,0]*w).astype(np.int32), 0, w-1)
            areas = gt_boxes[:,2] * gt_boxes[:,3]

            # 为每格开 A 个槽位
            slots  = -np.ones((h, w, A), dtype=np.int32)

            order = np.argsort(areas) if prefer_small else np.arange(gt_boxes.shape[0])
            for nn in order:
                i0, j0 = int(yi[nn]), int(xi[nn])
                for di in range(-pos_radius, pos_radius+1):
                    for dj in range(-pos_radius, pos_radius+1):
                        ii, jj = i0 + di, j0 + dj
                        if 0 <= ii < h and 0 <= jj < w:
                            # 找空槽
                            for aa in range(A):
                                if slots[ii, jj, aa] < 0:
                                    slots[ii, jj, aa] = nn
                                    break

            # 写入监督
            pos_idx = np.where(slots >= 0)  # (ii,jj,aa)
            for ii, jj, aa in zip(*pos_idx):
                n = int(slots[ii, jj, aa])
                obj[ii, jj, aa, 0] = 1.
                cls[ii, jj, aa, gt_classes[n]] = 1.
                box[ii, jj, aa] = gt_boxes[n]

        # 固定长度 GT（评估用）
        n = gt_boxes.shape[0]
        gt_boxes_pad   = np.zeros((max_boxes, 4), np.float32)
        gt_classes_pad = np.zeros((max_boxes,), np.int32) - 1
        if n > 0:
            k_lim = min(n, max_boxes)
            gt_boxes_pad[:k_lim]   = gt_boxes[:k_lim]
            gt_classes_pad[:k_lim] = gt_classes[:k_lim]

        x = {"feats": feats, "rgb": rgb, "mask": valid_mask}
        y = {
            "obj": obj, "cls": cls, "box": box, "valid_mask": valid_mask,
            "gt_boxes": gt_boxes_pad, "gt_classes": gt_classes_pad,
            "gt_counts": np.array([n], np.int32),
        }
        yield x, y

def build_dataset(npz_path, image_size=768, patch_size=16,
                  batch_size=2, shuffle=True, max_boxes=200,
                  w_max_override=None, num_classes_override=None,
                  anchors_per_cell=3, pos_radius=1):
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
                                 pos_radius=pos_radius)

    output_signature = (
        {
            "feats": tf.TensorSpec(shape=(H0, w_max, C0), dtype=tf.float32),
            "rgb":   tf.TensorSpec(shape=(H0, w_max, 3),  dtype=tf.float32),
            "mask":  tf.TensorSpec(shape=(H0, w_max, 1),  dtype=tf.float32),
        },
        {
            "obj":        tf.TensorSpec(shape=(H0, w_max, A, 1),           dtype=tf.float32),
            "cls":        tf.TensorSpec(shape=(H0, w_max, A, num_classes), dtype=tf.float32),
            "box":        tf.TensorSpec(shape=(H0, w_max, A, 4),           dtype=tf.float32),
            "valid_mask": tf.TensorSpec(shape=(H0, w_max, 1),              dtype=tf.float32),
            "gt_boxes":   tf.TensorSpec(shape=(max_boxes, 4),              dtype=tf.float32),
            "gt_classes": tf.TensorSpec(shape=(max_boxes,),                dtype=tf.int32),
            "gt_counts":  tf.TensorSpec(shape=(1,),                        dtype=tf.int32),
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
class CrossAttnBlock(tf.keras.layers.Layer):
    def __init__(self, num_heads=4, key_dim=64, attn_dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.mha = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=key_dim, dropout=attn_dropout, name="cross_mha"
        )
        self.norm_q = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm_out = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(key_dim * num_heads * 2, activation="gelu"),
            tf.keras.layers.Dense(key_dim * num_heads),
        ], name="ffn")

    def call(self, q_tokens, kv_tokens, attn_mask=None, training=False):
        # q_tokens/kv_tokens: (B, L, C)
        qn = self.norm_q(q_tokens)
        attn = self.mha(query=qn, value=kv_tokens, key=kv_tokens,
                        attention_mask=attn_mask, training=training)  # (B,L,C')
        x = q_tokens + attn
        y = self.norm_out(x)
        y = x + self.ffn(y)
        return y  # (B, L, C')

class YoloDinoCrossAttnDetector(tf.keras.Model):
    def __init__(self, num_classes, anchors_per_cell=3, base_channels=256,
                 attn_heads=4, attn_dim=64, attn_dropout=0.0, fuse="concat",
                 w_obj=1.0, w_cls=1.0, w_box=2.0, **kwargs):
        super().__init__(**kwargs)
        self.K = num_classes
        self.A = anchors_per_cell
        self.w_obj, self.w_cls, self.w_box = w_obj, w_cls, w_box
        self.fuse = fuse  # "concat" | "sum" | "gated"

        # YOLO 风格主干（查询来自 RGB）
        self.rgb_stem = tf.keras.layers.Conv2D(base_channels, 3, padding="same", activation="relu")
        self.rgb_neck1 = tf.keras.layers.Conv2D(base_channels, 3, padding="same", activation="relu")
        self.rgb_neck2 = tf.keras.layers.Conv2D(base_channels, 3, padding="same", activation="relu")

        # DINO 引导（K/V）
        self.dino_proj = tf.keras.layers.Conv2D(base_channels, 1, padding="same", activation=None)

        # 坐标编码（拼接到两侧）
        self.coord_proj = tf.keras.layers.Conv2D(32, 1, padding="same", activation="relu")

        # Cross-Attention（Q=RGB tokens, K/V=DINO tokens）
        self.cross = CrossAttnBlock(num_heads=attn_heads, key_dim=attn_dim, attn_dropout=attn_dropout)
        self.post = tf.keras.layers.Conv2D(base_channels, 1, padding="same", activation="relu")
        self.gate = self.add_weight(
            name="fuse_gate",
            shape=(),
            initializer=tf.keras.initializers.Constant(0.5),
            trainable=True
        )


        self.obj_head = tf.keras.layers.Conv2D(self.A, 1, padding="same", activation=None, name="obj_logits")
        self.cls_head = tf.keras.layers.Conv2D(self.A * self.K, 1, padding="same", activation=None, name="cls_logits")
        self.box_head = tf.keras.layers.Conv2D(self.A * 4,   1, padding="same", activation=None, name="box_raw")

        self.loss_tracker  = tf.keras.metrics.Mean(name="loss")
        self.obj_loss_trk  = tf.keras.metrics.Mean(name="obj_loss")
        self.cls_loss_trk  = tf.keras.metrics.Mean(name="cls_loss")
        self.box_loss_trk  = tf.keras.metrics.Mean(name="box_loss")
        self.pos_cnt_trk   = tf.keras.metrics.Mean(name="pos_per_img")

    @property
    def metrics(self):
        return [self.loss_tracker, self.obj_loss_trk, self.cls_loss_trk, self.box_loss_trk, self.pos_cnt_trk]

    def _coord_grid(self, x):
        B = tf.shape(x)[0]; H = tf.shape(x)[1]; W = tf.shape(x)[2]
        y = (tf.cast(tf.range(H), tf.float32) + 0.5) / tf.cast(H, tf.float32)
        x_ = (tf.cast(tf.range(W), tf.float32) + 0.5) / tf.cast(W, tf.float32)
        yv = tf.tile(tf.reshape(y, [1, H, 1, 1]), [B, 1, W, 1])
        xv = tf.tile(tf.reshape(x_, [1, 1, W, 1]), [B, H, 1, 1])
        return tf.concat([yv, xv], axis=-1)

    def _tokens_and_mask(self, feat_map, valid_mask):
        # feat_map: (B,H,W,C)  valid_mask: (B,H,W,1)
        B = tf.shape(feat_map)[0]; H = tf.shape(feat_map)[1]; W = tf.shape(feat_map)[2]
        L = H * W
        tokens = tf.reshape(feat_map, [B, L, tf.shape(feat_map)[-1]])
        key_pad = tf.reshape(valid_mask[..., 0] > 0.5, [B, 1, L])  # (B,1,L), 将在 MHA 内广播到 (B,Lq,Lk)
        return tokens, key_pad

    def call(self, inputs, training=False):
        f = inputs["feats"]      # (B,H,W,Cf)
        r = inputs["rgb"]        # (B,H,W,3)
        m = inputs["mask"]       # (B,H,W,1)
        g = self._coord_grid(f)   # (B,H,W,2)

        # 主干 (queries)
        q_in = tf.concat([r, g], axis=-1)
        q_in = self.coord_proj(q_in)
        q = self.rgb_stem(q_in)
        q = self.rgb_neck1(q)
        q = self.rgb_neck2(q)     # (B,H,W,C)

        # 引导 (keys/values)
        kv_in = tf.concat([f, g], axis=-1)
        kv = self.dino_proj(kv_in)  # (B,H,W,C)

        # tokens + mask
        q_tok, key_pad_mask = self._tokens_and_mask(q, m)    # (B,L,C), (B,1,Lk)
        kv_tok, _ = self._tokens_and_mask(kv, m)

        # Cross-Attention（只用 key_pad_mask；Keras 会广播到 (B,Lq,Lk)）
        attn_tok = self.cross(q_tok, kv_tok, attn_mask=key_pad_mask, training=training)  # (B,L,C')
        B = tf.shape(q)[0]; H = tf.shape(q)[1]; W = tf.shape(q)[2]
        attn_map = tf.reshape(attn_tok, [B, H, W, tf.shape(attn_tok)[-1]])

        # 融合
        if self.fuse == "concat":
            x = tf.concat([q, attn_map], axis=-1)
        elif self.fuse == "sum":
            # 对齐通道
            if q.shape[-1] != attn_map.shape[-1]:
                attn_map = tf.keras.layers.Conv2D(int(q.shape[-1]), 1, padding="same")(attn_map)
            x = q + attn_map
        elif self.fuse == "gated":
            # 学习门控（标量 0~1）
            x = (1.0 - tf.sigmoid(self.gate)) * q + tf.sigmoid(self.gate) * attn_map
        else:
            x = tf.concat([q, attn_map], axis=-1)

        x = self.post(x)  # (B,H,W,C)

        # 头部
        obj_logits = self.obj_head(x)                          # (B,H,W,A)
        cls_logits = self.cls_head(x)                          # (B,H,W,A*K)
        box_raw    = self.box_head(x)                          # (B,H,W,A*4)

        # 整形
        B, H, W = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        obj_logits = tf.reshape(obj_logits, [B, H, W, self.A, 1])
        cls_logits = tf.reshape(cls_logits, [B, H, W, self.A, self.K])
        box_raw    = tf.reshape(box_raw,    [B, H, W, self.A, 4])

        obj = tf.sigmoid(obj_logits)
        cls = tf.sigmoid(cls_logits)
        box = tf.sigmoid(box_raw)
        return {"obj": obj, "cls": cls, "box": box,
                "obj_logits": obj_logits, "cls_logits": cls_logits, "box_raw": box_raw}

    def _sigmoid_focal_logits(self, logits, targets, alpha=0.25, gamma=2.0):
        ce = tf.nn.sigmoid_cross_entropy_with_logits(labels=targets, logits=logits)
        p  = tf.sigmoid(logits)
        p_t = targets * p + (1. - targets) * (1. - p)
        return (targets * alpha + (1. - targets) * (1. - alpha)) * tf.pow(1. - p_t, gamma) * ce

    def _compute_losses(self, y_true, y_pred):
        valid = y_true["valid_mask"]                      # (B,H,W,1)
        obj_t = y_true["obj"]                             # (B,H,W,A,1)
        cls_t = y_true["cls"]                             # (B,H,W,A,K)
        box_t = y_true["box"]                             # (B,H,W,A,4)

        obj_logits = y_pred["obj_logits"]                 # (B,H,W,A,1)
        cls_logits = y_pred["cls_logits"]                 # (B,H,W,A,K)
        box_p      = y_pred["box"]                        # (B,H,W,A,4)

        # 有效掩码扩展到 anchors 维
        valid_a = tf.cast(tf.expand_dims(valid, axis=3), tf.float32)  # (B,H,W,1,1)
        valid_a = tf.broadcast_to(valid_a, tf.shape(obj_t))           # (B,H,W,A,1)

        focal = self._sigmoid_focal_logits(obj_logits, obj_t)
        pos_mask = obj_t * valid_a
        neg_mask = (1. - obj_t) * valid_a
        pos_loss = tf.reduce_sum(focal * pos_mask) / (tf.reduce_sum(pos_mask) + 1e-6)
        neg_loss = tf.reduce_sum(focal * neg_mask) / (tf.reduce_sum(neg_mask) + 1e-6)
        obj_loss = pos_loss + neg_loss

        # 分类（单类默认 w_cls=0，不算）
        cls_loss = 0.0
        if self.w_cls > 0.0:
            cls_all = tf.nn.sigmoid_cross_entropy_with_logits(labels=cls_t, logits=cls_logits)
            cls_all = tf.reduce_mean(cls_all, axis=-1, keepdims=True)     # (B,H,W,A,1)
            cls_loss = tf.reduce_sum(cls_all * pos_mask) / (tf.reduce_sum(pos_mask) + 1e-6)

        # GIoU（仅正样本）
        giou = giou_loss_xyxy(boxes_cxcywh_to_xyxy(box_p),
                              boxes_cxcywh_to_xyxy(box_t))                # (B,H,W,A,1)
        box_loss = tf.reduce_sum(giou * pos_mask) / (tf.reduce_sum(pos_mask) + 1e-6)

        total = self.w_obj*obj_loss + self.w_cls*cls_loss + self.w_box*box_loss
        pos_per_img = tf.reduce_mean(tf.reduce_sum(pos_mask, axis=[1,2,3,4]))
        return total, obj_loss, cls_loss, box_loss, pos_per_img

    def train_step(self, data):
        x, y = data
        with tf.GradientTape() as tape:
            pred = self(x, training=True)
            total, obj_l, cls_l, box_l, pos_per_img = self._compute_losses(y, pred)
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.loss_tracker.update_state(total)
        self.obj_loss_trk.update_state(obj_l)
        self.cls_loss_trk.update_state(cls_l)
        self.box_loss_trk.update_state(box_l)
        self.pos_cnt_trk.update_state(pos_per_img)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data
        pred = self(x, training=False)
        total, obj_l, cls_l, box_l, pos_per_img = self._compute_losses(y, pred)
        self.loss_tracker.update_state(total)
        self.obj_loss_trk.update_state(obj_l)
        self.cls_loss_trk.update_state(cls_l)
        self.box_loss_trk.update_state(box_l)
        self.pos_cnt_trk.update_state(pos_per_img)
        return {m.name: m.result() for m in self.metrics}

# -------------------- 评估 -------------------- #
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
            mask3 = np.broadcast_to(vmask[..., None], (H, W, A))  # (H,W,A)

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
        print(f"\n[Eval@Epoch {epoch+1}] mAP@0.5 = {mAP:.4f} | mean TP IoU@0.5 = {mIoU:.4f}")
        logs["val_map50"] = mAP; logs["val_mean_tp_iou"] = mIoU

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
    parser.add_argument("--save_dir", default="./ckpt_tf_crossattn")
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

    # Cross-Attn 超参
    parser.add_argument("--attn_heads", type=int, default=4)
    parser.add_argument("--attn_dim", type=int, default=64)
    parser.add_argument("--attn_dropout", type=float, default=0.0)
    parser.add_argument("--fuse", type=str, default="gated", choices=["concat","sum","gated"])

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

    # 数据集
    train_ds, meta_tr = build_dataset(args.train_npz, args.image_size, args.patch_size,
                                      batch_size=args.batch_size, shuffle=True,  max_boxes=args.max_boxes,
                                      w_max_override=global_w, num_classes_override=num_classes,
                                      anchors_per_cell=args.anchors_per_cell, pos_radius=args.pos_radius)
    valid_ds, meta_va = build_dataset(args.valid_npz, args.image_size, args.patch_size,
                                      batch_size=args.batch_size, shuffle=False, max_boxes=args.max_boxes,
                                      w_max_override=global_w, num_classes_override=num_classes,
                                      anchors_per_cell=args.anchors_per_cell, pos_radius=args.pos_radius)
    print(f"[Data] H={meta_tr['H']}  W_max={meta_tr['W_max']}  C={meta_tr['C']}  A={meta_tr['A']}  K={num_classes}")

    # 模型
    model = YoloDinoCrossAttnDetector(
        num_classes=num_classes,
        anchors_per_cell=args.anchors_per_cell,
        base_channels=256,
        attn_heads=args.attn_heads,
        attn_dim=args.attn_dim,
        attn_dropout=args.attn_dropout,
        fuse=args.fuse,
        w_obj=args.obj_weight, w_cls=args.cls_weight, w_box=args.box_weight,
    )
    dummy_feats = tf.zeros((1, meta_tr["H"], meta_tr["W_max"], meta_tr["C"]), tf.float32)
    dummy_rgb  = tf.zeros((1, meta_tr["H"], meta_tr["W_max"], 3), tf.float32)
    dummy_mask = tf.ones((1, meta_tr["H"], meta_tr["W_max"], 1), tf.float32)
    _ = model({"feats": dummy_feats, "rgb": dummy_rgb, "mask": dummy_mask}, training=False)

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

    model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs, callbacks=[ckpt, es, eval_cb])

    print("\n[Eval] valid set @ IoU=0.5")
    eval_valid = evaluate_map50_iou(model, valid_ds, num_classes,
                                    score_thresh=args.score_thresh, iou_thresh=args.iou_thresh,
                                    max_dets=args.max_dets, score_mode=args.score_mode)
    print(f"mAP@0.5={eval_valid['mAP50']:.4f}  mean_TP_IoU@0.5={eval_valid['mean_TP_IoU']:.4f}  "
          f"per-class AP={eval_valid['per_class_AP50']}  gt={eval_valid['gt_per_class']}")

    if args.test_npz:
        test_ds, _ = build_dataset(args.test_npz, args.image_size, args.patch_size,
                                   batch_size=args.batch_size, shuffle=False, max_boxes=args.max_boxes,
                                   w_max_override=global_w, num_classes_override=num_classes,
                                   anchors_per_cell=args.anchors_per_cell, pos_radius=args.pos_radius)
        print("\n[Eval] test set @ IoU=0.5")
        eval_test = evaluate_map50_iou(model, test_ds, num_classes,
                                       score_thresh=args.score_thresh, iou_thresh=args.iou_thresh,
                                       max_dets=args.max_dets, score_mode=args.score_mode)
        print(f"mAP@0.5={eval_test['mAP50']:.4f}  mean_TP_IoU@0.5={eval_test['mean_TP_IoU']:.4f}  "
              f"per-class AP={eval_test['per_class_AP50']}  gt={eval_test['gt_per_class']}")

    model.save_weights(os.path.join(args.save_dir, "final.weights.h5"))
    print(f"\n[Done] weights saved to {args.save_dir}")

if __name__ == "__main__":
    main()
