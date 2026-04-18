# -*- coding: utf-8 -*-
"""
check_npz_labels.py
仅读取 NPZ（不解码原图），体检 detection/segmentation 标签是否与训练脚本匹配。
- 复用训练脚本的网格推断与标签解析逻辑，保证一致性
- 输出汇总统计 + 每样本体检结果，并可保存 JSON/CSV

依赖：numpy, tensorflow, (可选) pandas

python look.py \
  --npz "/home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/train_dino_dataset.npz" \
  --image_size 768 --patch_size 16 \
  --anchors_per_cell 1 --pos_radius 1 \
  --max_samples 1000 \
  --save_json ./npz_audit.json --save_csv ./npz_audit.csv


"""

import os
import json
import argparse
import numpy as np
import tensorflow as tf

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# -------------------- 基础工具（与训练脚本保持一致） -------------------- #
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
    grid_x, grid_y = np.meshgrid(xs, ys)
    mask = np.zeros((h*w,), np.float32)
    px = grid_x.reshape(-1); py = grid_y.reshape(-1)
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

def parse_label_any(npz, key):
    """
    返回：
      classes:  (N,) int32
      boxes:    (N,4) float32  cx,cy,w,h (0~1)
      segs:     list 长度 N：None / polygons_norm(list) / {"rle_uncompressed":True,"size":[h,w],"mask":np.ndarray}
      seg_valid:(N,) bool
      img_hw:   (H, W, C)
    """
    img_hw = np.array(npz[f"{key}_image_hw"], np.int32)
    H_img, W_img = int(img_hw[0]), int(img_hw[1])

    raw = decode_label_bytes(npz[f"{key}_label_bytes"])
    if not _looks_like_json(raw):
        y = parse_yolo_txt(raw)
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
        bw =  w / max(W_img, 1)
        bh =  h / max(H_img, 1)
        classes.append(cid)
        boxes.append([cx, cy, bw, bh])

        seg = ann.get("segmentation", None)
        if seg is None:
            segs.append(None); seg_valid.append(False); continue
        if isinstance(seg, list):  # polygons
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
            counts = seg["counts"]; size = seg["size"][:2]
            if isinstance(counts, list):
                m = _rle_counts_to_mask_uncompressed(size, counts).astype(np.float32)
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

def list_sample_names(npz):
    return sorted(k[:-9] for k in npz.files if k.endswith("_features"))

def infer_grid(feats_len: int, image_size: int, patch_size: int):
    h_p = image_size // patch_size
    if h_p <= 0:
        raise ValueError("image_size / patch_size 非法")
    if feats_len % h_p != 0:
        raise ValueError(f"特征长度 {feats_len} 不能被 H={h_p} 整除（image_size/patch_size 不匹配）")
    w_p = feats_len // h_p
    return h_p, w_p

def boxes_cxcywh_to_xyxy(b):
    cx, cy, w, h = tf.unstack(tf.convert_to_tensor(b, dtype=tf.float32), axis=-1)
    x1 = tf.clip_by_value(cx - w/2., 0., 1.)
    y1 = tf.clip_by_value(cy - h/2., 0., 1.)
    x2 = tf.clip_by_value(cx + w/2., 0., 1.)
    y2 = tf.clip_by_value(cy + h/2., 0., 1.)
    return tf.stack([x1, y1, x2, y2], axis=-1)

# H×W 矩形 ROI（二值 mask），用于与分割栅格 IoU 对比
def rect_mask_from_box_grid(box_cxcywh, H, W):
    cx, cy, bw, bh = box_cxcywh
    ys = (np.arange(H, dtype=np.float32) + 0.5) / float(H)
    xs = (np.arange(W, dtype=np.float32) + 0.5) / float(W)
    Y = ys[:, None]; X = xs[None, :]
    m = (np.abs(Y - cy) <= bh/2.0) & (np.abs(X - cx) <= bw/2.0)
    return m.astype(np.float32)

def rasterize_one_instance_mask(seg_item, H, W):
    if seg_item is None:
        return np.zeros((H, W), np.float32), False
    if isinstance(seg_item, dict) and seg_item.get("rle_uncompressed", False):
        m = seg_item["mask"].astype(np.float32)[..., None]   # (h_img, w_img, 1)
        m = tf.image.resize(m, [H, W], method=tf.image.ResizeMethod.AREA).numpy()[..., 0]
        return (m >= 0.5).astype(np.float32), True
    if isinstance(seg_item, list):
        return _polygons_to_mask(seg_item, H, W), True
    return np.zeros((H, W), np.float32), False

# 锚点分配（与训练生成器一致的 “小目标优先 + 半径” 填充）
def assign_positives(H, W, A, boxes_cxcywh, prefer_small=True, pos_radius=1):
    n = boxes_cxcywh.shape[0]
    slots = -np.ones((H, W, A), dtype=np.int32)
    if n == 0:
        return slots
    ys = np.clip((boxes_cxcywh[:,1] * H).astype(np.int32), 0, H-1)
    xs = np.clip((boxes_cxcywh[:,0] * W).astype(np.int32), 0, W-1)
    areas = boxes_cxcywh[:,2] * boxes_cxcywh[:,3]
    order = np.argsort(areas) if prefer_small else np.arange(n)
    for idx in order:
        i0, j0 = int(ys[idx]), int(xs[idx])
        for di in range(-pos_radius, pos_radius+1):
            for dj in range(-pos_radius, pos_radius+1):
                ii, jj = i0 + di, j0 + dj
                if 0 <= ii < H and 0 <= jj < W:
                    for a in range(A):
                        if slots[ii, jj, a] < 0:
                            slots[ii, jj, a] = idx
                            break
    return slots  # -1 表示负样本

def iou_masks(m1, m2):
    inter = float(np.sum(m1 * m2))
    a1 = float(np.sum(m1)); a2 = float(np.sum(m2))
    return inter / (a1 + a2 - inter + 1e-9) if (a1 > 0 or a2 > 0) else 1.0

# -------------------- 主体检查 -------------------- #
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--npz", required=True, help="NPZ 路径（含 *_features / *_label_bytes / *_image_hw）")
    ap.add_argument("--image_size", type=int, default=768)
    ap.add_argument("--patch_size", type=int, default=16)
    ap.add_argument("--anchors_per_cell", type=int, default=1)
    ap.add_argument("--pos_radius", type=int, default=1)
    ap.add_argument("--max_samples", type=int, default=0, help="0 表示全量")
    ap.add_argument("--save_json", type=str, default="", help="保存体检 JSON")
    ap.add_argument("--save_csv",  type=str, default="", help="保存体检 CSV（需要 pandas）")
    args = ap.parse_args()

    npz = np.load(args.npz, allow_pickle=False)
    keys = list_sample_names(npz)
    if not keys:
        raise RuntimeError("NPZ 内未找到 *_features 键")

    if args.max_samples > 0:
        keys = keys[:args.max_samples]

    H = args.image_size // args.patch_size

    # 全局统计
    total_imgs = 0
    total_gt = 0
    total_seg_valid = 0
    total_oob_boxes = 0
    total_zero_area = 0
    pos_counts = []
    gt_matched_counts = []
    pos_with_seg_mask = []

    per_class_counts = {}
    bbox_area_grid = []  # 以网格为度量：bw*bh

    iou_bbox_vs_seg_all = []

    rows_for_csv = []

    for k in keys:
        feats = npz[f"{k}_features"]
        feats_len, C = feats.shape[0], feats.shape[1]
        try:
            h, w = infer_grid(feats_len, args.image_size, args.patch_size)
        except Exception as e:
            print(f"[GridError] {k}: {e}")
            continue

        total_imgs += 1

        classes, boxes, segs, seg_valid, img_hw = parse_label_any(npz, k)
        n = boxes.shape[0]
        total_gt += n
        if n > 0:
            # 归一化检查 & 面积检查
            oob = np.any((boxes < 0.) | (boxes > 1.))
            total_oob_boxes += int(oob)
            zero_area = np.any((boxes[:,2] <= 0.) | (boxes[:,3] <= 0.))
            total_zero_area += int(zero_area)

            # 类别统计
            for cid in classes.tolist():
                per_class_counts[cid] = per_class_counts.get(cid, 0) + 1

            bbox_area_grid.extend((boxes[:,2] * boxes[:,3]).tolist())

        # 分割可用性
        seg_valid_this = int(seg_valid.sum()) if len(seg_valid) else 0
        total_seg_valid += seg_valid_this

        # 锚点分配
        slots = assign_positives(h, w, args.anchors_per_cell, boxes, prefer_small=True, pos_radius=args.pos_radius)
        pos_cnt = int(np.sum(slots >= 0))
        pos_counts.append(pos_cnt)
        matched_gt = len(np.unique(slots[slots >= 0])) if n > 0 else 0
        gt_matched_counts.append(matched_gt)

        # 计算与分割相关的 “正样本中有掩码”的占比
        pos_idx_ijA = np.argwhere(slots >= 0)
        pos_has_seg = 0
        bbox_vs_seg_ious = []

        for (ii, jj, aa) in pos_idx_ijA:
            gid = int(slots[ii, jj, aa])
            if gid < 0 or gid >= n:
                continue
            # 该正样本对应的 GT 是否有有效 mask
            ok = False
            m_seg = None
            if gid < len(segs):
                m_seg, ok = rasterize_one_instance_mask(segs[gid], h, w)
            if ok:
                pos_has_seg += 1
                # bbox vs seg IoU（在 H×W 网格上）
                m_box = rect_mask_from_box_grid(boxes[gid], h, w)
                bbox_vs_seg_ious.append(iou_masks(m_box, m_seg))

        # 汇总 IoU（样本级：取均值）
        if len(bbox_vs_seg_ious):
            iou_bbox_vs_seg_all.append(float(np.mean(bbox_vs_seg_ious)))

        pos_with_seg_mask.append(pos_has_seg)

        # 记录 CSV 行
        rows_for_csv.append({
            "key": k,
            "H": h, "W": w, "C": int(C),
            "num_gt": int(n),
            "num_seg_valid": int(seg_valid_this),
            "pos_count": int(pos_cnt),
            "gt_matched": int(matched_gt),
            "pos_with_seg": int(pos_has_seg),
            "has_oob_box": int(1 if (n>0 and ((boxes<0.).any() or (boxes>1.).any())) else 0),
            "has_zero_area_box": int(1 if (n>0 and ((boxes[:,2]<=0.).any() or (boxes[:,3]<=0.).any())) else 0),
            "mean_bbox_vs_seg_iou": (float(np.mean(bbox_vs_seg_ious)) if len(bbox_vs_seg_ious) else np.nan),
        })

    # -------------------- 打印汇总 -------------------- #
    print("\n========== NPZ 标签体检报告 ==========")
    print(f"样本数: {total_imgs}")
    print(f"总 GT 数: {total_gt}")
    print(f"有分割标注的实例数: {total_seg_valid}  (占比 { (total_seg_valid / max(total_gt,1)) * 100:.2f}% )")
    print(f"存在越界（<0或>1）bbox 的样本数: {total_oob_boxes}")
    print(f"存在零面积 bbox 的样本数: {total_zero_area}")

    if len(bbox_area_grid):
        areas = np.array(bbox_area_grid, np.float32)
        print(f"bbox 面积（相对整幅）统计：mean={areas.mean():.6f}, p50={np.percentile(areas,50):.6f}, p90={np.percentile(areas,90):.6f}")

    if len(pos_counts):
        pc = np.array(pos_counts, np.int32)
        print(f"每图正样本锚点数：mean={pc.mean():.2f}, p50={np.percentile(pc,50):.2f}, p90={np.percentile(pc,90):.2f}, min={pc.min()}, max={pc.max()}")
    if len(gt_matched_counts) and total_gt>0:
        gm = np.array(gt_matched_counts, np.int32)
        # 注意：这是“每图被至少一个锚覆盖的 GT 数”，不是比例；真实比例需除以每图 GT
        print(f"每图被覆盖的 GT 数（≥1 正锚）：mean={gm.mean():.2f}")
    if len(pos_with_seg_mask) and len(pos_counts):
        pw = np.array(pos_with_seg_mask, np.float32)
        pc = np.array(pos_counts, np.float32) + 1e-9
        ratio = (pw / pc)
        print(f"正样本中具有有效分割掩码的比例：mean={ratio.mean():.4f}, p50={np.percentile(ratio,50):.4f}")

    if len(iou_bbox_vs_seg_all):
        ibs = np.array(iou_bbox_vs_seg_all, np.float32)
        print(f"（样本级）bbox vs seg IoU：mean={ibs.mean():.4f}, p25={np.percentile(ibs,25):.4f}, p50={np.percentile(ibs,50):.4f}, p75={np.percentile(ibs,75):.4f}")

    if per_class_counts:
        print("类别分布：", dict(sorted(per_class_counts.items(), key=lambda x: x[0])))

    # -------------------- 定位异常样本（Top-N） -------------------- #
    # 1) 正样本很少
    few_pos = sorted(rows_for_csv, key=lambda r: r["pos_count"])[:10]
    # 2) bbox vs seg IoU 极低（可能坐标/尺寸不一致）
    low_iou = [r for r in rows_for_csv if not np.isnan(r["mean_bbox_vs_seg_iou"])]
    low_iou = sorted(low_iou, key=lambda r: r["mean_bbox_vs_seg_iou"])[:10]

    print("\n[Top10] 正样本极少的样本：")
    for r in few_pos:
        print(f"  {r['key']}: pos={r['pos_count']}, gt={r['num_gt']}, seg_valid={r['num_seg_valid']}")

    print("\n[Top10] bbox 与 seg 栅格 IoU 最低的样本：")
    for r in low_iou:
        print(f"  {r['key']}: IoU={r['mean_bbox_vs_seg_iou']:.4f}, gt={r['num_gt']}, seg_valid={r['num_seg_valid']}")

    # -------------------- 导出 -------------------- #
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump({
                "summary": {
                    "num_samples": total_imgs,
                    "num_gt": total_gt,
                    "num_seg_instances": total_seg_valid,
                    "num_oob_box_samples": total_oob_boxes,
                    "num_zero_area_box_samples": total_zero_area,
                },
                "per_class_counts": per_class_counts,
                "rows": rows_for_csv
            }, f, ensure_ascii=False)
        print(f"\n[Saved] JSON 报告: {args.save_json}")

    if args.save_csv:
        try:
            import pandas as pd
            df = pd.DataFrame(rows_for_csv)
            df.to_csv(args.save_csv, index=False)
            print(f"[Saved] CSV 报告: {args.save_csv}")
        except Exception as e:
            print(f"[Warn] 保存 CSV 失败：{e}（需要安装 pandas）")


if __name__ == "__main__":
    main()
