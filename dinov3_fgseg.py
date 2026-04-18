# -*- coding: utf-8 -*-

import os, glob, io, argparse, multiprocessing as mp, json
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import cv2, numpy as np, torch
from PIL import Image
import torchvision.transforms.functional as TF
from tqdm import tqdm

# ---------- CLI ----------
def parse_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset_root", required=True, help="数据集根目录（含 train/valid/test）")
    p.add_argument("--out_root", required=True, help="所有输出 npz、临时文件的存放目录")
    p.add_argument("--gpus", type=int, nargs="+", default=[0], help="可用 GPU ID 列表")
    p.add_argument("--dinov3_repo", required=True, help="本地 dinov3-main 仓库路径")
    p.add_argument("--weights_dir", required=True, help="已下载模型权重所在目录")
    p.add_argument("--model_name", default="dinov3_vitl16", choices=["dinov3_vitl16"], help="模型名")
    p.add_argument("--image_size", type=int, default=768, help="长边 resize 后尺寸（保证能被 patch_size 整除）")
    p.add_argument("--patch_size", type=int, default=16, help="ViT patch size")
    p.add_argument("--jpeg_quality", type=int, default=90, help="保存 JPEG 时的压缩质量")
    p.add_argument("--compress_npz", action="store_true", help="是否对最终 npz 使用 deflate 压缩（更小但更慢）")
    return p.parse_args()

# ---------- 常量 ----------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
N_LAYERS      = 24
MODEL_FILES   = {
    "dinov3_vitl16": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
}

# ---------- 特征抽取 ----------
def resize_transform(img: Image.Image, image_size: int, patch_size: int) -> torch.Tensor:
    w, h = img.size
    new_h = image_size
    new_w = int(w * new_h / h)
    new_w = (new_w // patch_size) * patch_size
    return TF.to_tensor(TF.resize(img, (new_h, new_w)))

def get_model(repo_path: str, weights_dir: str, model_name: str, gpu_id: int):
    device = f"cuda:{gpu_id}"
    model = torch.hub.load(repo_or_dir=repo_path, model=model_name,
                           source="local", pretrained=False, force_reload=True)
    weights_path = os.path.join(weights_dir, MODEL_FILES[model_name])
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model

def extract_features(img_bgr: np.ndarray, model, device, n_layers: int,
                     image_size: int, patch_size: int):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img_rgb)
    img_resized = resize_transform(img, image_size, patch_size)
    img_norm = TF.normalize(img_resized, IMAGENET_MEAN, IMAGENET_STD)
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.float16):
        feats = model.get_intermediate_layers(img_norm.unsqueeze(0).to(device),
                                              n=range(n_layers), reshape=True, norm=True)
        x = feats[-1].squeeze().to(torch.float16).contiguous().cpu()  # (C,H,W)
        dim = x.shape[0]
        x = x.view(dim, -1).permute(1, 0).contiguous()               # (HW,C)
    return x.numpy()

def _encode_jpg(img_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img_bgr,
                           [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed.")
    return np.frombuffer(buf.tobytes(), dtype=np.uint8)

# ---------- 标签构建（与训练端 parse_label_any 完全兼容） ----------
def _first_existing(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None

def _label_sidecars(img_path: str):
    """返回同名标签候选路径（优先 JSON，其次 TXT）。"""
    base = os.path.basename(img_path)
    stem, _ = os.path.splitext(base)

    # 常见目录：labels / annotations
    candidates_json = [
        img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit('.', 1)[0] + ".json",
        img_path.replace(os.sep + "images" + os.sep, os.sep + "annotations" + os.sep).rsplit('.', 1)[0] + ".json",
        ]
    candidates_txt = [
        img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit('.', 1)[0] + ".txt",
        ]
    return _first_existing(candidates_json), _first_existing(candidates_txt)

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))

def _yolo_txt_to_coco_json(txt_bytes: bytes, H: int, W: int) -> bytes:
    """
    把 YOLO(.txt) 转成 COCO-JSON。
    支持：
      - 检测：cls cx cy w h
      - 分割：cls x1 y1 x2 y2 ...（归一化多边形）
      - 检测+分割：cls cx cy w h x1 y1 x2 y2 ...
    坐标均视为归一化；输出 bbox/seg 为像素坐标。
    """
    text = txt_bytes.decode("utf-8", "replace").strip()
    if not text:
        return b""

    anns = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        try:
            cls = int(float(parts[0]))
        except Exception:
            continue
        vals = [float(x) for x in parts[1:]]
        poly = None
        bbox = None

        if len(vals) >= 6 and (len(vals) % 2 == 0):
            # 纯 polygon：cls x1 y1 x2 y2 ...
            poly_norm = vals
        elif len(vals) >= 9 and ((len(vals) - 4) % 2 == 0):
            # 框 + polygon：cls cx cy w h x1 y1 ...
            cx, cy, w, h = vals[:4]
            x1 = (cx - w/2.0) * W
            y1 = (cy - h/2.0) * H
            bbox = [float(_clamp(x1, 0, W-1)),
                    float(_clamp(y1, 0, H-1)),
                    float(_clamp(w * W, 0, W)),
                    float(_clamp(h * H, 0, H))]
            poly_norm = vals[4:]
        elif len(vals) == 4:
            # 只有框：cls cx cy w h
            cx, cy, w, h = vals
            x1 = (cx - w/2.0) * W
            y1 = (cy - h/2.0) * H
            bbox = [float(_clamp(x1, 0, W-1)),
                    float(_clamp(y1, 0, H-1)),
                    float(_clamp(w * W, 0, W)),
                    float(_clamp(h * H, 0, H))]
            poly_norm = None
        else:
            # 无法解析
            continue

        if poly_norm is not None:
            # 归一化多边形 -> 像素
            if len(poly_norm) % 2 != 0 or len(poly_norm) < 6:
                poly = None
            else:
                xs = poly_norm[0::2]
                ys = poly_norm[1::2]
                poly = []
                for x, y in zip(xs, ys):
                    poly.append(float(_clamp(x * W, 0, W-1)))
                    poly.append(float(_clamp(y * H, 0, H-1)))
            # bbox 若未给则由 polygon 计算
            if poly is not None and bbox is None:
                xs = poly[0::2]; ys = poly[1::2]
                if xs and ys:
                    x_min = max(0.0, min(xs)); x_max = min(W*1.0-1, max(xs))
                    y_min = max(0.0, min(ys)); y_max = min(H*1.0-1, max(ys))
                    bbox = [float(x_min), float(y_min),
                            float(max(1.0, x_max - x_min)), float(max(1.0, y_max - y_min))]

        ann = {"category_id": int(cls)}
        if bbox is not None:
            ann["bbox"] = [float(bbox[0]), float(bbox[1]),
                           float(bbox[2]), float(bbox[3])]
        if poly is not None:
            ann["segmentation"] = [poly]  # COCO: list of polygons
        anns.append(ann)

    if not anns:
        return b""
    jd = {"width": int(W), "height": int(H), "anns": anns}
    return json.dumps(jd, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

def _build_label_bytes(img_path: str, H: int, W: int) -> bytes:
    """
    优先读取 JSON；否则把 YOLO(.txt) 转 COCO-JSON；都没有则返回 b''。
    """
    json_path, txt_path = _label_sidecars(img_path)

    # 优先 JSON（不做任何截断/修改，直接原样塞进 label_bytes）
    if json_path:
        try:
            with open(json_path, "rb") as f:
                raw = f.read()
            # 简单校验：必须能解析成 JSON
            json.loads(raw.decode("utf-8", "replace"))
            return raw
        except Exception as e:
            print(f"[WARN] Bad JSON for {os.path.basename(img_path)} -> {json_path}: {e}")

    # 其次尝试 YOLO(.txt) -> COCO-JSON（支持 polygon）
    if txt_path:
        try:
            with open(txt_path, "rb") as f:
                txt = f.read()
            jb = _yolo_txt_to_coco_json(txt, H, W)
            return jb if jb else txt  # 转换失败就退回原 YOLO 文本（仅 bbox）
        except Exception as e:
            print(f"[WARN] Read/convert TXT failed for {os.path.basename(img_path)} -> {txt_path}: {e}")

    # 都没有：空
    return b""

# ---------- worker ----------
def worker(gpu_id, image_paths, args, temp_path):
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    model = get_model(args.dinov3_repo, args.weights_dir, args.model_name, gpu_id)

    bucket = {}
    for img_path in tqdm(image_paths, desc=f"GPU{gpu_id}", position=gpu_id, leave=False):
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"[GPU{gpu_id}] Failed to read {img_path}")
            continue

        feats = extract_features(img_bgr, model, device, N_LAYERS,
                                 args.image_size, args.patch_size)

        h0, w0, c0 = img_bgr.shape
        label_bytes = _build_label_bytes(img_path, h0, w0)

        base = os.path.basename(img_path)
        bucket[f"{base}_features"]     = feats
        bucket[f"{base}_image_jpeg"]   = _encode_jpg(img_bgr, args.jpeg_quality)
        bucket[f"{base}_image_hw"]     = np.array([h0, w0, c0], np.int32)
        bucket[f"{base}_label_bytes"]  = np.frombuffer(label_bytes, np.uint8)

    if bucket:
        np.savez(temp_path, **bucket)
        return temp_path
    return None

# ---------- 合并分片 ----------
def stream_merge(temp_files, out_npz, compress):
    if not temp_files:
        return False
    comp = ZIP_DEFLATED if compress else ZIP_STORED
    if os.path.exists(out_npz):
        os.remove(out_npz)
    with ZipFile(out_npz, 'w', compression=comp, allowZip64=True) as zout:
        for tfile in tqdm(temp_files, desc="Merging shards"):
            with ZipFile(tfile, 'r') as zin:
                for name in zin.namelist():
                    zout.writestr(name, zin.read(name))
    return True

# ---------- 主逻辑 ----------
def main():
    args = parse_cli()
    mp.set_start_method("spawn", force=True)

    if not os.path.isdir(args.dataset_root):
        raise FileNotFoundError(f"dataset_root not found: {args.dataset_root}")
    os.makedirs(args.out_root, exist_ok=True)

    for split in ["train", "valid", "test"]:
        img_dir = os.path.join(args.dataset_root, split, "images")
        if not os.path.isdir(img_dir):
            print(f"[{split}] Not found, skip.")
            continue
        all_imgs = sorted(glob.glob(os.path.join(img_dir, '*')))
        if not all_imgs:
            print(f"[{split}] No images, skip.")
            continue

        print(f"\n=== {split.upper()}: {len(all_imgs)} images ===")
        chunks = np.array_split(all_imgs, len(args.gpus))
        tasks, temp_files = [], []
        for gpu, paths in zip(args.gpus, chunks):
            if paths.size == 0:
                continue
            tfile = os.path.join(args.out_root, f"tmp_{split}_{gpu}.npz")
            temp_files.append(tfile)
            tasks.append((gpu, paths.tolist(), args, tfile))

        with mp.Pool(len(tasks)) as pool:
            res = pool.starmap(worker, tasks)
        good = [p for p in res if p]
        out_npz = os.path.join(args.out_root, f"{split}_dino_dataset.npz")

        if stream_merge(good, out_npz, args.compress_npz):
            with ZipFile(out_npz, 'r') as zf:
                arr_cnt = len([n for n in zf.namelist() if n.endswith('.npy')])
            print(f"[{split}] Saved {arr_cnt} arrays → {out_npz}")
        else:
            print(f"[{split}] Nothing processed!")

        # 清理 temp
        for f in temp_files:
            try: os.remove(f)
            except: pass

if __name__ == "__main__":
    main()

'''
Data Loading Example (与训练端完全匹配):
  data = np.load('.../train_dino_dataset.npz')  # allow_pickle=False
  key = 'some_image.jpg'
  feats = data[f'{key}_features']               # float16/float32 (HW, C)
  jpg  = data[f'{key}_image_jpeg']              # uint8 bytes -> cv2.imdecode
  hw   = data[f'{key}_image_hw']                # [H, W, C]
  lab  = bytes(memoryview(data[f'{key}_label_bytes'])).decode('utf-8')  # 可能是 COCO-JSON 或 YOLO-txt
'''

