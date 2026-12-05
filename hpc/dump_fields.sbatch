#!/bin/bash
#SBATCH --job-name=kiln-dump
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/dump_fields.sbatch —— 导出逐节点场，供空间分布诊断图使用
# ----------------------------------------------------------------------------
# 与 smoothness.sbatch 的区别：这里把每一步的 T_pred / T_true /
# |∇T|_pred / |∇T|_true 按节点存成 npz，可以看"多出来的梯度在哪"。
#
# 只跑两个代表档：A0（基线，误差最低）与 A6（AB2，误差最高）。
# 若要看某一档，改下面数组即可。
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

SPECS=("A0 42" "A6 42")
IDX=${SLURM_ARRAY_TASK_ID:-0}
set -- ${SPECS[$IDX]}
ARM=$1
SEED=$2

DUMP_DIR="$PROJECT_DIR/result/smoothness_fields"
mkdir -p "$DUMP_DIR"

echo "===== 场导出  档=$ARM seed=$SEED ====="
date

$PYTHON "$PROJECT_DIR/diagnose_smoothness.py" \
    --ckpt "$OUT_DIR/${ARM}_s${SEED}/best.pth" \
    --dataset "$DATASET" \
    --split test \
    --steps 100 \
    --ring 1 \
    --tag "${ARM}_s${SEED}" \
    --dump_dir "$DUMP_DIR" \
    --out "$PROJECT_DIR/result/smoothness/${ARM}_s${SEED}.json"

RC=$?
echo "===== 档=$ARM seed=$SEED 结束 (exit=$RC) ====="
date
exit $RC
