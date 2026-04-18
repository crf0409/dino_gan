#!/bin/bash
# =============================================================================
# Few-Shot Segmentation 并行实验脚本 (3 GPU)
#
# 使用方法:
#   nohup bash run_all_experiments.sh > experiment.log 2>&1 &
#
# 查看进度:
#   tail -f experiment.log
#   tail -f logs_fss/gpu0.log  (GPU 0 详细日志)
#   tail -f logs_fss/gpu1.log  (GPU 1 详细日志)
#   tail -f logs_fss/gpu2.log  (GPU 2 详细日志)
# =============================================================================

set -e

# 配置
VOC_ROOT="dataset_seg/VOCdevkit/VOC2012"
LOG_DIR="logs_fss"
EPOCHS=50
BATCH_SIZE=4

mkdir -p ${LOG_DIR}

# 日志函数
log_info() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

# 运行单个实验 (带GPU指定)
run_experiment() {
    local gpu_id=$1
    local exp_id=$2
    local encoder=$3
    local decoder=$4
    local fold=$5
    local shot=$6

    local exp_name="${exp_id}_${encoder}_${decoder}_fold${fold}_${shot}shot"

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [GPU${gpu_id}] 开始: ${exp_name}"

    CUDA_VISIBLE_DEVICES=${gpu_id} python -m src.train_fss \
        --encoder ${encoder} \
        --decoder ${decoder} \
        --voc_root ${VOC_ROOT} \
        --fold ${fold} \
        --shot ${shot} \
        --epochs ${EPOCHS} \
        --batch_size ${BATCH_SIZE} \
        --exp_name ${exp_name}

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [GPU${gpu_id}] 完成: ${exp_name}"
}

# GPU 0 任务队列
run_gpu0() {
    log_info "GPU 0 开始运行..."

    # EXP-001: ResNet-50 + HDMNet (fold 0,1)
    for fold in 0 1; do
        for shot in 1 5; do
            run_experiment 0 "EXP-001" "resnet50" "hdmnet" ${fold} ${shot}
        done
    done

    # EXP-101: ResNet-50 + SlowFast (fold 0,1)
    for fold in 0 1; do
        for shot in 1 5; do
            run_experiment 0 "EXP-101" "resnet50" "slowfast" ${fold} ${shot}
        done
    done

    log_info "GPU 0 全部完成!"
}

# GPU 1 任务队列
run_gpu1() {
    log_info "GPU 1 开始运行..."

    # EXP-001: ResNet-50 + HDMNet (fold 2,3)
    for fold in 2 3; do
        for shot in 1 5; do
            run_experiment 1 "EXP-001" "resnet50" "hdmnet" ${fold} ${shot}
        done
    done

    # EXP-101: ResNet-50 + SlowFast (fold 2,3)
    for fold in 2 3; do
        for shot in 1 5; do
            run_experiment 1 "EXP-101" "resnet50" "slowfast" ${fold} ${shot}
        done
    done

    log_info "GPU 1 全部完成!"
}

# GPU 2 任务队列
run_gpu2() {
    log_info "GPU 2 开始运行..."

    # EXP-003: DINOv3-S + HDMNet (all folds)
    for fold in 0 1 2 3; do
        for shot in 1 5; do
            run_experiment 2 "EXP-003" "dinov3_vits16plus" "hdmnet" ${fold} ${shot}
        done
    done

    # EXP-102: DINOv3-S + SlowFast (all folds)
    for fold in 0 1 2 3; do
        for shot in 1 5; do
            run_experiment 2 "EXP-102" "dinov3_vits16plus" "slowfast" ${fold} ${shot}
        done
    done

    log_info "GPU 2 全部完成!"
}

# =============================================================================
# 主程序 - 并行启动3个GPU
# =============================================================================

log_info "========================================================"
log_info "       Few-Shot Segmentation 并行实验开始"
log_info "       GPU 0, 1, 2 同时运行"
log_info "========================================================"

START_TIME=$(date +%s)

# 并行启动3个GPU任务
run_gpu0 > ${LOG_DIR}/gpu0.log 2>&1 &
PID0=$!
log_info "GPU 0 启动 (PID: $PID0)"

run_gpu1 > ${LOG_DIR}/gpu1.log 2>&1 &
PID1=$!
log_info "GPU 1 启动 (PID: $PID1)"

run_gpu2 > ${LOG_DIR}/gpu2.log 2>&1 &
PID2=$!
log_info "GPU 2 启动 (PID: $PID2)"

log_info "========================================================"
log_info "等待所有GPU完成..."
log_info "查看各GPU进度: tail -f ${LOG_DIR}/gpu[0-2].log"
log_info "========================================================"

# 等待所有任务完成
wait $PID0
log_info "GPU 0 已完成"

wait $PID1
log_info "GPU 1 已完成"

wait $PID2
log_info "GPU 2 已完成"

# 统计
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))

log_info "========================================================"
log_info "       所有实验完成!"
log_info "       总耗时: ${HOURS}小时 ${MINUTES}分钟"
log_info "========================================================"

# 汇总结果
log_info "实验结果汇总:"
echo ""
echo "| GPU | 实验 | 完成数 |"
echo "|-----|------|--------|"
echo "| 0 | ResNet+HDMNet/SlowFast fold0,1 | $(grep -c '完成' ${LOG_DIR}/gpu0.log 2>/dev/null || echo 0) |"
echo "| 1 | ResNet+HDMNet/SlowFast fold2,3 | $(grep -c '完成' ${LOG_DIR}/gpu1.log 2>/dev/null || echo 0) |"
echo "| 2 | DINOv3+HDMNet/SlowFast all | $(grep -c '完成' ${LOG_DIR}/gpu2.log 2>/dev/null || echo 0) |"
echo ""
log_info "详细日志: ${LOG_DIR}/gpu[0-2].log"
log_info "模型权重: ${LOG_DIR}/EXP-*/best.pth"
