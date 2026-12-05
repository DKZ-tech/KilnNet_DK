#!/bin/bash
#SBATCH --job-name=kiln-ext
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-27
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
#SBATCH --mail-type=END,FAIL
# ============================================================================
# hpc/extend_seeds.sbatch —— 扩充随机种子（45-48），提升统计功效
# ----------------------------------------------------------------------------
# 动机：修正后的真实自回归结果显示"物理约束全部劣于纯数据基线"，
#       但每档只有 3 个种子，A5 与 A0 的差异（t=0.63）不显著。
#       补 4 个种子后 n=7，可对核心结论做更有力的统计检验。
#
# 数组 0-27 → 7 档 × 4 个新种子（45,46,47,48）
#
# 提交：
#   sbatch hpc/extend_seeds.sbatch
# 跑完后重评 + 汇总：
#   sbatch hpc/reeval_ar_ext.sbatch
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CONFIGS=(A0 A1 A2 A3 A4 A5 A6)
NEW_SEEDS=(45 46 47 48)

N_ARM=${#CONFIGS[@]}
NSEED=${#NEW_SEEDS[@]}
MAX_IDX=$(( N_ARM * NSEED - 1 ))

IDX=${SLURM_ARRAY_TASK_ID:-0}
if [ "$IDX" -gt "$MAX_IDX" ]; then
    echo "❌ 数组下标 $IDX 越界（应为 0-$MAX_IDX）"
    exit 1
fi

ARM_IDX=$(( IDX / NSEED ))
SEED_IDX=$(( IDX % NSEED ))
CFG="${CONFIGS[$ARM_IDX]}"
SEED_ONE="${NEW_SEEDS[$SEED_IDX]}"
RUN_DIR="$OUT_DIR/${CFG}_s${SEED_ONE}"

echo "===== 扩充种子任务  档=$CFG  seed=$SEED_ONE  (下标 $IDX / 0-$MAX_IDX) ====="
date
echo "输出目录: $RUN_DIR"

# 已跑过就跳过（断点续跑）
if [ -f "$RUN_DIR/metrics_test.json" ]; then
    echo "✓ $RUN_DIR 已有结果，跳过训练"
    exit 0
fi

$PYTHON "$PROJECT_DIR/run_ablation.py" \
    --preset formal \
    --only "$CFG" \
    --seeds "$SEED_ONE" \
    --seed_dir on \
    --dataset "$DATASET" \
    --out_dir "$OUT_DIR" \
    --epochs "$EPOCHS" \
    --batch "$BATCH" \
    --rollout_steps "$ROLLOUT_STEPS" \
    --eval_splits "$EVAL_SPLITS" \
    --skip_done \
    --no_summary

RC=$?
echo "===== 档=$CFG seed=$SEED_ONE 结束 (exit=$RC) ====="
date
exit $RC
