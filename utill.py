import numpy as np, json, argparse, textwrap, os, sys

def short(s, n=100):          # 打印预览
    s = s.strip().replace("\n", " ")
    return textwrap.shorten(s, width=n, placeholder=" ...")

def inspect(npz_path, max_samples=30):
    data = np.load(npz_path, allow_pickle=False)
    names = sorted(k[:-9] for k in data.files if k.endswith("_features"))
    print(f"\n[NPZ] {npz_path}\n总样本: {len(names)}\n{'-'*120}")
    for i, k in enumerate(names[:max_samples]):
        raw = bytes(memoryview(data[f"{k}_label_bytes"])).decode("utf-8", "replace").strip()
        header = f"[{i:03d}] {k}"
        if not raw:
            print(f"{header:<40} EMPTY label_bytes"); continue

        # 判断 YOLO / JSON
        if not (raw.startswith("{") or raw.startswith("[")):
            n_line = len([ln for ln in raw.splitlines() if ln.strip()])
            print(f"{header:<40} YOLO  | 框数={n_line:<3d} | SEG=✖ | 预览: {short(raw)}")
            continue

        try:
            jd = json.loads(raw)
        except Exception as e:
            print(f"{header:<40} JSON parse ERROR: {e} | 预览: {short(raw)}")
            continue

        anns = jd.get("anns", jd if isinstance(jd, list) else [])
        seg_types = {"poly":0,"rle":0,"none":0,"other":0}
        for a in anns:
            seg = a.get("segmentation")
            if seg is None:                   seg_types["none"] += 1
            elif isinstance(seg, list):       seg_types["poly"] += 1
            elif isinstance(seg, dict):       seg_types["rle"]  += 1
            else:                             seg_types["other"]+= 1
        print(f"{header:<40} COCO | ann={len(anns):<3d} | seg_types={seg_types} | 预览: {short(raw)}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("npz_path", help=".npz 文件路径")
    p.add_argument("--max_samples", type=int, default=30)
    args = p.parse_args()
    inspect(args.npz_path, args.max_samples)
