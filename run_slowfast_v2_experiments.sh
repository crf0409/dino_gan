#!/bin/bash
# SlowFast V2 实验脚本
# 目标: 全面超越 HDMNet

set -e

LOG_DIR="logs_fss_v2"
mkdir -p $LOG_DIR

echo "========================================"
echo "   SlowFast V2 Few-Shot Segmentation   "
echo "========================================"
echo "实验开始时间: $(date)"
echo ""

# 实验配置
ENCODER="dinov3_vits16plus"
DECODER="slowfast_v2"
EPOCHS=50
BATCH_SIZE=4
LR=0.0001
VOC_ROOT="dataset_seg/VOCdevkit/VOC2012"

# 函数: 运行单个实验
run_experiment() {
    local FOLD=$1
    local SHOT=$2
    local GPU=$3

    EXP_NAME="EXP-201_${ENCODER}_${DECODER}_fold${FOLD}_${SHOT}shot"

    echo "[$(date +%H:%M:%S)] Starting: $EXP_NAME on GPU $GPU"

    CUDA_VISIBLE_DEVICES=$GPU python -m src.train_fss \
        --encoder $ENCODER \
        --decoder $DECODER \
        --voc_root $VOC_ROOT \
        --fold $FOLD \
        --shot $SHOT \
        --epochs $EPOCHS \
        --batch_size $BATCH_SIZE \
        --lr $LR \
        --log_dir $LOG_DIR \
        --exp_name $EXP_NAME \
        2>&1 | tee "${LOG_DIR}/${EXP_NAME}.log"

    echo "[$(date +%H:%M:%S)] Completed: $EXP_NAME"
}

# 选择运行模式
MODE=${1:-"sequential"}

if [ "$MODE" == "parallel" ]; then
    echo "模式: 并行运行 (3 GPUs)"
    echo ""

    # GPU 0: Fold 0,1
    (
        run_experiment 0 1 0
        run_experiment 0 5 0
        run_experiment 1 1 0
        run_experiment 1 5 0
    ) &
    PID0=$!

    # GPU 1: Fold 2,3
    (
        run_experiment 2 1 1
        run_experiment 2 5 1
        run_experiment 3 1 1
        run_experiment 3 5 1
    ) &
    PID1=$!

    # 等待完成
    wait $PID0
    wait $PID1

else
    echo "模式: 顺序运行"
    echo ""

    GPU=${2:-0}
    echo "使用 GPU: $GPU"
    echo ""

    for FOLD in 0 1 2 3; do
        for SHOT in 1 5; do
            run_experiment $FOLD $SHOT $GPU
        done
    done
fi

echo ""
echo "========================================"
echo "   所有实验完成!                         "
echo "========================================"
echo "结束时间: $(date)"
echo ""

# 汇总结果
echo "实验结果汇总:"
echo "=============="
python3 << 'EOF'
import os
import csv
from pathlib import Path

logs_dir = Path('logs_fss_v2')
results = []

for exp_dir in sorted(logs_dir.glob('EXP-*')):
    log_file = exp_dir / 'training_log.csv'
    if log_file.exists():
        with open(log_file) as f:
            reader = list(csv.DictReader(f))
            if reader:
                best_iou = float(reader[-1]['best_iou'])
                results.append((exp_dir.name, best_iou))

if results:
    print(f"\n{'实验名称':<50} {'Best mIoU':>10}")
    print("-" * 62)
    for name, iou in results:
        print(f"{name:<50} {iou*100:>9.2f}%")

    # 计算平均
    avg_1shot = sum(iou for name, iou in results if '1shot' in name) / sum(1 for name, _ in results if '1shot' in name) if any('1shot' in name for name, _ in results) else 0
    avg_5shot = sum(iou for name, iou in results if '5shot' in name) / sum(1 for name, _ in results if '5shot' in name) if any('5shot' in name for name, _ in results) else 0

    print("-" * 62)
    print(f"{'1-shot 平均':<50} {avg_1shot*100:>9.2f}%")
    print(f"{'5-shot 平均':<50} {avg_5shot*100:>9.2f}%")
else:
    print("暂无实验结果")
EOF

echo ""
echo "对比 HDMNet 基准:"
echo "  HDMNet 1-shot: 56.76%"
echo "  HDMNet 5-shot: 60.10%"
echo ""
echo "日志目录: $LOG_DIR"
