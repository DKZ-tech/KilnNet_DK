#!/bin/bash
#SBATCH --job-name=kiln-rear
#SBATCH --partition=gpu                     # ULHPC=Iris 集群的 gpu 分区
#SBATCH --gres=gpu:volta:1                  # Iris V100 (volta) SXM2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-20                        # 7 档 × 3 seed = 21 个并行任务
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
#SBATCH --mail-type=END,FAIL
# ============================================================================
# hpc/reeval_ar.sbatch —— 用**修正后的自回归评估**重跑全部 21 个 checkpoint
# ----------------------------------------------------------------------------
# 背景：evaluate_kiln.py 原先在 teacher_forcing=False 时只传了 delta_prev，
#       从未把预测写回 graph.x，导致"rollout"实际是"真值输入下的逐帧单步"。
#       修正后才是真正的自回归（预测→输入→再预测→误差累积）。
#
# 本作业**不做任何训练**：直接复用各档已有的 best.pth，只重新评估。
# 因此单个任务只需几分钟（100 步 × 2 个划分），21 个并行约 10~15 分钟。
#
# 产出：
#   result/ablation/<档>_s<seed>/metrics_{valid,test}.json   ← 新（真自回归）
#   result/ablation/<档>_s<seed>/metrics_{valid,test}_tf.json ← 旧（教师强制，备份）
#   result/ablation/<档>_s<seed>/eval_{valid,test}.log        ← 本次评估日志
#
# 提交：
#   mkdir -p hpc/logs
#   sbatch hpc/reeval_ar.sbatch
#
# 跑完后在 HPC 上汇总（会直接覆盖 summary.*，旧的已备份为 summary_*.tf.*）：
#   python run_ablation.py --summary_only --preset formal \
#       --dataset data/datapkls --out_dir result/ablation --eval_splits valid,test
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

# 档位顺序必须与 run_ablation.py 的 ABLATION 定义一致
CONFIGS=(A0 A1 A2 A3 A4 A5 A6)
N_ARM=${#CONFIGS[@]}

IFS=',' read -ra SEED_ARR <<< "$SEEDS"
NSEED=${#SEED_ARR[@]}
MAX_IDX=$(( N_ARM * NSEED - 1 ))

IDX=${SLURM_ARRAY_TASK_ID:-0}
if [ "$IDX" -gt "$MAX_IDX" ]; then
    echo "❌ SLURM_ARRAY_TASK_ID=$IDX 越界：NSEED=$NSEED 时数组应为 0-$MAX_IDX"
    exit 1
fi

ARM_IDX=$(( IDX / NSEED ))
SEED_IDX=$(( IDX % NSEED ))
CFG="${CONFIGS[$ARM_IDX]}"
SEED_ONE="${SEED_ARR[$SEED_IDX]}"
RUN_DIR="$OUT_DIR/${CFG}_s${SEED_ONE}"
CKPT="$RUN_DIR/best.pth"

echo "===== 自回归重评估  档=$CFG seed=$SEED_ONE  (下标 $IDX / 0-$MAX_IDX) ====="
date
echo "checkpoint: $CKPT"
[ -f "$CKPT" ] || { echo "❌ 找不到 $CKPT"; exit 1; }

# ---- 备份旧指标（教师强制口径），只备份一次 ----
for sp in ${EVAL_SPLITS//,/ }; do
    if [ -f "$RUN_DIR/metrics_${sp}.json" ] && [ ! -f "$RUN_DIR/metrics_${sp}_tf.json" ]; then
        cp "$RUN_DIR/metrics_${sp}.json" "$RUN_DIR/metrics_${sp}_tf.json"
        echo "已备份旧指标 → metrics_${sp}_tf.json"
    fi
done

RC_ALL=0
for sp in ${EVAL_SPLITS//,/ }; do
    echo ""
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

echo ""
echo "===== 档=$CFG seed=$SEED_ONE 结束 (exit=$RC_ALL) ====="
date
exit $RC_ALL
