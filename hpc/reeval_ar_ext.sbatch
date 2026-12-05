#!/bin/bash
#SBATCH --job-name=kiln-rear2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-27                        # 7 档 × 4 个新种子（45-48）
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
#SBATCH --mail-type=END,FAIL
# ============================================================================
# hpc/reeval_ar_ext.sbatch —— 对扩充种子（45-48）跑**真自回归**重评估
# ----------------------------------------------------------------------------
# 训练端（extend_seeds.sbatch）产出的 metrics_* 是训练时按 teacher forcing
# 口径算的；这里用修正后的 evaluate_kiln.py 覆盖为真自回归指标。
# 不训练，只评估；单任务约 5 分钟。
#
# 依赖：extend_seeds.sbatch（作业 6276352）已跑完
# 提交：sbatch hpc/reeval_ar_ext.sbatch
# 之后汇总（n=7）：
#   python run_ablation.py --summary_only --preset formal \
#       --dataset data/datapkls --out_dir result/ablation --eval_splits valid,test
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

echo "===== 扩充种子自回归重评估  档=$CFG seed=$SEED_ONE ====="
date
echo "checkpoint: $CKPT"
[ -f "$CKPT" ] || { echo "❌ 找不到 $CKPT（训练可能还没跑完）"; exit 1; }

RC_ALL=0
for sp in ${EVAL_SPLITS//,/ }; do
    if [ -f "$RUN_DIR/metrics_${sp}.json" ] && [ ! -f "$RUN_DIR/metrics_${sp}_tf.json" ]; then
        cp "$RUN_DIR/metrics_${sp}.json" "$RUN_DIR/metrics_${sp}_tf.json"
        echo "已备份训练期指标 → metrics_${sp}_tf.json"
    fi
    echo "----- split=$sp -----"
    $PYTHON "$PROJECT_DIR/evaluate_kiln.py" \
        --ckpt "$CKPT" \
        --dataset "$DATASET" \
        --split "$sp" \
        --rollout_steps "$ROLLOUT_STEPS" \
        --tag "${CFG}_s${SEED_ONE}" \
        --out "$RUN_DIR/metrics_${sp}.json" \
        --source_r2 2>&1 | tee "$RUN_DIR/eval_${sp}.log"
    RC=${PIPESTATUS[0]}
    [ "$RC" -ne 0 ] && RC_ALL=$RC
done

echo "===== 档=$CFG seed=$SEED_ONE 结束 (exit=$RC_ALL) ====="
date
exit $RC_ALL
