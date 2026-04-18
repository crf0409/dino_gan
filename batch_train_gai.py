#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
多数据集自动训练调度器：
- 最多并行占用 GPU 1/2/3（通过 CUDA_VISIBLE_DEVICES 精确隔离）
- 每个任务独立 .log 文件
- 任务结束后强制执行 gc.collect()
- 自动创建日志目录、防呆检查路径是否存在
- 可在 JOBS 中追加/修改数据集对
"""

import os
import sys
import time
import json
import gc
import subprocess
from pathlib import Path
from typing import List, Dict, Optional

TRAIN_SCRIPT = "train_gai.py"

GPU_IDS: List[int] = [1, 2, 3]

COMMON_ARGS = [
    "--image_size", "768",
    "--patch_size", "16",
    "--epochs", "50",
    "--lr", "1e-3",
    "--augment",
]

JOBS: List[Dict[str, str]] = [
    {
        "name": "blueberry_bruising",
        "train": "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Bruising Segmentation Dataset/Blueberry Bruising Segmentation Dataset/train_dino_dataset.npz",
        "valid": "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Bruising Segmentation Dataset/Blueberry Bruising Segmentation Dataset/valid_dino_dataset.npz",
    },
    {
        "name": "blueberry_cluster",
        "train": "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Cluster Detection Dataset/Blueberry Cluster Detection Dataset/train_dino_dataset.npz",
        "valid": "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Cluster Detection Dataset/Blueberry Cluster Detection Dataset/valid_dino_dataset.npz",
    },
    {
        "name": "blueberry_seg_sam1",
        "train": "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Segmentation Dataset/Blueberry Segmentation Dataset/Blueberry-seg with SAM/1-seg-1/train_dino_dataset.npz",
        "valid": "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Segmentation Dataset/Blueberry Segmentation Dataset/Blueberry-seg with SAM/1-seg-1/valid_dino_dataset.npz",
    },
    {
        "name": "peanut_citra_v3",
        "train": "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_citra_v3/peanut_citra_v3/train_dino_dataset.npz",
        "valid": "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_citra_v3/peanut_citra_v3/valid_dino_dataset.npz",
    },
    {
        "name": "peanut_tifton_citra_all",
        "train": "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_tifton_citra_all/peanut_tifton_citra_all/train_dino_dataset.npz",
        "valid": "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_tifton_citra_all/peanut_tifton_citra_all/valid_dino_dataset.npz",
    },
    {
        "name": "peanut_tifton_patch",
        "train": "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_tifton_patch/peanut_tifton_patch/train_dino_dataset.npz",
        "valid": "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_tifton_patch/peanut_tifton_patch/valid_dino_dataset.npz",
    },
    {
        "name": "peanut_seg",
        "train": "/home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/train_dino_dataset.npz",
        "valid": "/home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset/valid_dino_dataset.npz",
    },
]
# ==========================================


def _sanitize_name(s: str) -> str:
    # 用于日志文件名：去掉路径分隔符、空白替换为下划线
    return (
        s.replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )


def build_cmd(train_npz: str, valid_npz: str) -> List[str]:
    return [
        sys.executable, TRAIN_SCRIPT,
        "--train_npz", train_npz,
        "--valid_npz", valid_npz,
        *COMMON_ARGS,
    ]


def main():
    # 防呆：训练脚本检查
    if not (Path(TRAIN_SCRIPT).exists() or Path(TRAIN_SCRIPT).is_absolute()):
        print(f"[FATAL] 找不到训练脚本：{TRAIN_SCRIPT}")
        sys.exit(1)

    # 防呆：数据对检查 & 过滤不存在的
    valid_jobs: List[Dict[str, str]] = []
    for j in JOBS:
        t, v = Path(j["train"]), Path(j["valid"])
        if not t.exists():
            print(f"[WARN] train_npz 不存在，跳过：{t}")
            continue
        if not v.exists():
            print(f"[WARN] valid_npz 不存在，跳过：{v}")
            continue
        valid_jobs.append(j)

    if not valid_jobs:
        print("[FATAL] 没有可用任务，退出。")
        sys.exit(1)

    # 日志目录
    run_stamp = time.strftime("%Y%m%d-%H%M%S")
    log_root = Path("logs") / "train_gai" / run_stamp
    log_root.mkdir(parents=True, exist_ok=True)

    # 记录一次性配置
    (log_root / "config.json").write_text(json.dumps({
        "train_script": str(Path(TRAIN_SCRIPT).resolve()),
        "gpus": GPU_IDS,
        "common_args": COMMON_ARGS,
        "jobs": valid_jobs,
        "start_time": run_stamp,
    }, ensure_ascii=False, indent=2))

    # 进程槽位：gpu_id -> {proc, log_f, job}
    slots: Dict[int, Optional[Dict]] = {gid: None for gid in GPU_IDS}

    # 任务队列
    queue = valid_jobs.copy()
    finished = []
    failed = []

    print(f"[INFO] 共 {len(queue)} 个任务，最多并行 {len(GPU_IDS)} 个。日志目录：{log_root}")

    def try_launch_on(gpu_id: int):
        if not queue or slots[gpu_id] is not None:
            return
        job = queue.pop(0)
        cmd = build_cmd(job["train"], job["valid"])

        log_name = f"{_sanitize_name(job['name'])}.log"
        log_path = log_root / log_name
        log_f = open(log_path, "w", buffering=1)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        # 也把命令记录到日志头
        header = f"# CMD: CUDA_VISIBLE_DEVICES={gpu_id} " + " ".join([repr(c) if " " in c else c for c in cmd]) + "\n"
        log_f.write(header)
        log_f.flush()

        print(f"[LAUNCH] GPU{gpu_id}: {job['name']}  -> {log_path.name}")
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=os.getcwd(),
            text=True,
        )
        slots[gpu_id] = {"proc": proc, "log_f": log_f, "job": job, "log_path": str(log_path)}

    # 主循环：有空闲就发任务；检查结束就回收并 GC
    while queue or any(slots.values()):
        # 尝试填满空闲 GPU
        for gid in GPU_IDS:
            try_launch_on(gid)

        # 轮询已运行任务
        for gid in GPU_IDS:
            slot = slots[gid]
            if slot is None:
                continue
            proc: subprocess.Popen = slot["proc"]
            ret = proc.poll()
            if ret is None:
                continue  # 还在跑

            # 任务结束：收尾 + GC
            slot["log_f"].flush()
            slot["log_f"].close()
            job = slot["job"]
            if ret == 0:
                print(f"[DONE]  GPU{gid}: {job['name']}  -> OK")
                finished.append({"job": job, "gpu": gid, "rc": ret, "log": slot["log_path"]})
            else:
                print(f"[FAIL]  GPU{gid}: {job['name']}  -> RC={ret} (详见日志)")
                failed.append({"job": job, "gpu": gid, "rc": ret, "log": slot["log_path"]})

            # 清理引用后做显式 GC
            slots[gid] = None
            gc.collect()

        # 小憩一下，避免高频轮询
        time.sleep(2)

    # 汇总
    print("\n========== SUMMARY ==========")
    print(f"Total: {len(valid_jobs)}, OK: {len(finished)}, FAIL: {len(failed)}")
    if finished:
        print("\n[OK]")
        for it in finished:
            print(f"  - {it['job']['name']} (GPU{it['gpu']})  log: {it['log']}")
    if failed:
        print("\n[FAILED]")
        for it in failed:
            print(f"  - {it['job']['name']} (GPU{it['gpu']})  rc={it['rc']}  log: {it['log']}")
    print(f"\nLogs dir: {log_root}\n")


if __name__ == "__main__":
    main()
