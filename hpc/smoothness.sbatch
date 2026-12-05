#!/bin/bash
#SBATCH --job-name=kiln-smooth
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-20
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/smoothness.sbatch —— 过平滑机制诊断
# ----------------------------------------------------------------------------
# 目的：为论文的机制解释提供直接证据。
#       核心假说是"物理约束把预测场推向更平滑的解，抹掉喷口高梯度结构"。
#       本作业对每个 checkpoint 做 100 步真自回归，逐步记录
#       预测场梯度模长 / 真值场梯度模长 的比值。
#
# 判据：
#   若假说成立 → 约束档的梯度比 < A0 的梯度比，且误差越大比值越低。
#   若假说不成立 → 各档梯度比接近，说明劣化另有原因（需改写讨论）。
#
# 不做训练，只前向，单任务约 5 分钟。
#
# 提交：sbatch hpc/smoothness.sbatch
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CONFIGS=(A0 A1 A2 A3 A4 A5 A6)
IFS=',' read -ra SEED_ARR <<< "$SEEDS"
N_ARM=${#CONFIGS[@]}
NSEED=${#SEED_ARR[@]}

IDX=${SLURM_ARRAY_TASK_ID:-0}
ARM_IDX=$(( IDX / NSEED ))
SEED_IDX=$(( IDX % NSEED ))
CFG="${CONFIGS[$ARM_IDX]}"
SEED_ONE="${SEED_ARR[$SEED_IDX]}"

RUN_DIR="$OUT_DIR/${CFG}_s${SEED_ONE}"
CKPT="$RUN_DIR/best.pth"
SMOOTH_DIR="$PROJECT_DIR/result/smoothness"
mkdir -p "$SMOOTH_DIR"

echo "===== 过平滑诊断  档=$CFG seed=$SEED_ONE ====="
date
[ -f "$CKPT" ] || { echo "❌ 找不到 $CKPT"; exit 1; }

$PYTHON "$PROJECT_DIR/diagnose_smoothness.py" \
    --ckpt "$CKPT" \
    --dataset "$DATASET" \
    --split "${SPLIT:-test}" \
    --steps "$ROLLOUT_STEPS" \
    --tag "${CFG}_s${SEED_ONE}" \
    --out "$SMOOTH_DIR/${CFG}_s${SEED_ONE}.json"

RC=$?
echo "===== 档=$CFG seed=$SEED_ONE 结束 (exit=$RC) ====="
date
exit $RC
