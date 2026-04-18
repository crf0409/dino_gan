# -*- coding: utf-8 -*-
"""
一个用于批量处理数据集的自动化脚本。

该脚本包含一个硬编码的数据集路径列表，
然后按顺序为每个路径调用 'dinov3_fgseg.py' 脚本。

在每次调用完成后，它会执行一次垃圾回收（GC），以尝试释放内存。

此版本已更新，可以正确处理路径中的空格。

如何使用:
1. 确认下面的 DATASET_PATHS 列表包含了所有需要处理的数据集根目录。
2. 在终端中直接运行此脚本:
   python batch_process_dino.py
"""
import subprocess
import os
import gc
from typing import List
import shlex  # 导入 shlex 模块用于安全地处理命令行参数

# --- 固定配置 ---
# 您要执行的 Python 脚本。
# 假设此脚本和 `dinov3_fgseg.py` 在同一个目录下。
SCRIPT_TO_RUN = "dinov3_fgseg.py"

# 这是命令中不会改变的部分。
# 注意：每个参数和它的值都应该是列表中的独立元素。
BASE_ARGS = [
    "--gpus", "0", "1", "2", "3",
    "--dinov3_repo", "/home/siton02/md0/crf/dino_gan/dinov3-main",
    "--weights_dir", "/home/siton02/md0/crf/dino_gan/dino_model/models",
    "--model_name", "dinov3_vitl16",
    "--image_size", "768",
    "--patch_size", "16"
]

# --- 数据集路径列表 ---
# 将所有需要处理的数据集根目录的绝对路径添加到此列表中。
DATASET_PATHS: List[str] = [
    "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Bruising Segmentation Dataset/Blueberry Bruising Segmentation Dataset",
    "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Cluster Detection Dataset/Blueberry Cluster Detection Dataset",
    "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Maturity Dataset/Blueberry Maturity Dataset/Blueberry_maturiety",
    "/home/siton02/md0/crf/dino_gan/dataset/Blueberry Segmentation Dataset/Blueberry Segmentation Dataset/Blueberry-seg with SAM/1-seg-1",
    "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_citra_v3/peanut_citra_v3",
    "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_tifton_citra_all/peanut_tifton_citra_all",
    "/home/siton02/md0/crf/dino_gan/dataset/MARS-Peanut-Detection/MARS-Peanut-Detection/peanut_tifton_patch/peanut_tifton_patch",
    "/home/siton02/md0/crf/dino_gan/dataset/Peanut_Segmentation_Dataset"
]


def main():
    """主执行函数。"""
    dataset_paths = DATASET_PATHS

    if not dataset_paths:
        print("数据路径列表为空，脚本退出。")
        return

    print(f"总共找到 {len(dataset_paths)} 个数据集准备处理。")

    for i, path in enumerate(dataset_paths):
        print(f"\n{'='*80}")
        print(f"开始处理第 {i+1}/{len(dataset_paths)} 个数据集: {path}")
        print(f"{'='*80}\n")

        # 检查路径是否存在
        if not os.path.isdir(path):
            print(f"警告：目录不存在，跳过此路径 -> {path}")
            continue

        # --- 为本次循环构建完整的命令 ---
        # 假设 dataset_root 和 out_root 总是相同的路径
        dataset_root = path
        out_root = path

        command_list = [
                           "python",
                           SCRIPT_TO_RUN,
                           "--dataset_root", dataset_root,
                           "--out_root", out_root,
                       ] + BASE_ARGS

        # 使用 shlex.join 创建一个对 shell 安全的命令字符串
        # 这会自动为包含空格的参数加上引号
        safe_command = shlex.join(command_list)

        print(f"即将执行的命令:\n{safe_command}\n")

        # --- 执行命令 ---
        try:
            # 使用 shell=True 并传递完整的命令字符串来正确处理带空格的路径
            # check=True 表示如果命令返回非零退出码（即出错），则会抛出异常
            result = subprocess.run(safe_command, shell=True, check=True, text=True, capture_output=True)
            print(f"--- 成功完成对 {path} 的处理 ---")
            print("STDOUT:\n", result.stdout)

        except subprocess.CalledProcessError as e:
            print(f"\n--- 处理 {path} 时发生错误 ---")
            print(f"返回码: {e.returncode}")
            print(f"标准输出 (STDOUT):\n{e.stdout}")
            print(f"标准错误 (STDERR):\n{e.stderr}")
            print("继续处理下一个数据集...")
        except FileNotFoundError:
            print(f"错误：无法找到脚本 '{SCRIPT_TO_RUN}'。请确保它和本脚本在同一目录，或者在系统的 PATH 中。")
            break # 如果主脚本都找不到，就没必要继续了
        finally:
            # --- 强制执行垃圾回收 ---
            print("\n正在执行垃圾回收...")
            gc.collect()
            print("垃圾回收完成。")

    print(f"\n{'*'*80}")
    print("所有数据集处理完毕！")
    print(f"{'*'*80}")

if __name__ == "__main__":
    main()

