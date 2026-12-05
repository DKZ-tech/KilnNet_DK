#!/bin/bash
#SBATCH --job-name=kiln-smoothx
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-27
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/smoothness_ext.sbatch —— 对扩充种子（45-48）跑梯度诊断
# ----------------------------------------------------------------------------
# 与 smoothness.sbatch 相同，只把种子换成 45-48，把 n 从 3 提到 7。
# 结果写进同一个 result/smoothness/ 目录，文件名按 tag 区分（A0_s45 等），
# Fig8_gradient_diagnosis.py 会自动把 49 个 run 一起汇总。
#
# 依赖：extend_seeds.sbatch 已完成对应档位的训练
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CONFIGS=(A0 A1 A2 A3 A4 A5 A6)
NEW_SEEDS=(45 46 47 48)
N_ARM=${#CONFIGS[@]}
NSEED=${#NEW_SEEDS[@]}

IDX=${SLURM_ARRAY_TASK_ID:-0}
ARM_IDX=$(( IDX / NSEED ))
SEED_IDX=$(( IDX % NSEED ))
CFG="${CONFIGS[$ARM_IDX]}"
SEED_ONE="${NEW_SEEDS[$SEED_IDX]}"

RUN_DIR="$OUT_DIR/${CFG}_s${SEED_ONE}"
CKPT="$RUN_DIR/best.pth"
OUT_JSON="$PROJECT_DIR/result/smoothness/${CFG}_s${SEED_ONE}.json"

echo "===== 扩充种子梯度诊断  档=$CFG seed=$SEED_ONE ====="
date
[ -f "$CKPT" ] || { echo "❌ 找不到 $CKPT"; exit 1; }
[ -f "$OUT_JSON" ] && { echo "✓ 已存在，跳过"; exit 0; }

$PYTHON "$PROJECT_DIR/diagnose_smoothness.py" \
    --ckpt "$CKPT" \
    --dataset "$DATASET" \
    --split "${SPLIT:-test}" \
    --steps "$ROLLOUT_STEPS" \
    --ring 1 \
    --tag "${CFG}_s${SEED_ONE}" \
    --out "$OUT_JSON"

RC=$?
echo "===== 档=$CFG seed=$SEED_ONE 结束 (exit=$RC) ====="
date
exit $RC
