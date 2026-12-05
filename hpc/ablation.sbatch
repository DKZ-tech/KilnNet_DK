#!/bin/bash
#SBATCH --job-name=kiln-abl
#SBATCH --partition=gpu                     # ULHPC=Iris 集群的 gpu 分区
#SBATCH --gres=gpu:volta:1                  # Iris V100 (volta) SXM2 32GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-20                       # 7 档 × 3 seed = 21 个并行任务
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
#SBATCH --mail-type=END,FAIL
# ============================================================================
# hpc/ablation.sbatch —— 消融矩阵（SLURM 数组任务，7 档 × N seed 全并行）
# ----------------------------------------------------------------------------
# 数组下标 → (档, seed) 的映射：
#     档  = IDX / NSEED      （NSEED = SEEDS 里逗号分隔的个数）
#     seed= SEEDS[IDX % NSEED]
# 所以 --array 的上界必须是 N_ARM × NSEED - 1，即 7 × NSEED - 1。
#   · SEEDS=42        → NSEED=1 → --array=0-6
#   · SEEDS=42,43,44  → NSEED=3 → --array=0-20（默认）
# 改了 SEEDS 之后请同步改上面那行 --array（脚本里会再校验一次并报错退出）。
#
# 提交：
#   mkdir -p hpc/logs
#   sbatch hpc/ablation.sbatch
#   # 想只跑单 seed 快速看效果：
#   SEEDS=42 sbatch --array=0-6 hpc/ablation.sbatch
#
# 每个任务写自己的 result/ablation/<档>_s<seed>/metrics_*.json（互不冲突），
# 所以这里用 --no_summary；全部任务结束后再统一汇总：
#   python run_ablation.py --summary_only --dataset data/datapkls
#
# 断点续跑（某些任务失败/超时）：直接重新 sbatch，--skip_done 会跳过已完成项。
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

# 档位顺序必须与 run_ablation.py 里的 ABLATION 定义一致
CONFIGS=(A0 A1 A2 A3 A4 A5 A6)
N_ARM=${#CONFIGS[@]}

# SEEDS → 数组
IFS=',' read -ra SEED_ARR <<< "$SEEDS"
NSEED=${#SEED_ARR[@]}
MAX_IDX=$(( N_ARM * NSEED - 1 ))

IDX=${SLURM_ARRAY_TASK_ID:-0}
if [ "$IDX" -gt "$MAX_IDX" ]; then
    echo "❌ SLURM_ARRAY_TASK_ID=$IDX 越界：NSEED=$NSEED 时数组应为 0-$MAX_IDX"
    echo "   请把 --array 改成 0-$MAX_IDX，或减少 SEEDS"
    exit 1
fi

ARM_IDX=$(( IDX / NSEED ))
SEED_IDX=$(( IDX % NSEED ))
CFG="${CONFIGS[$ARM_IDX]}"
SEED_ONE="${SEED_ARR[$SEED_IDX]}"

echo "===== 消融任务 档=$CFG  seed=$SEED_ONE  (数组下标 $IDX / 0-$MAX_IDX) ====="
date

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
echo "===== 消融任务 档=$CFG seed=$SEED_ONE 结束 (exit=$RC) ====="
date

# 如果这是最后一个完成的任务，提示如何汇总
echo ""
echo "全部任务若已跑完，执行下面命令生成论文表格："
echo "  $PYTHON run_ablation.py --summary_only \\"
echo "      --dataset $DATASET --out_dir $OUT_DIR --eval_splits $EVAL_SPLITS"
echo "然后跑加速比基准（论文'加速比'一栏）："
echo "  CKPT=$OUT_DIR/A0_s42/best.pth FLUENT_SEC_PER_STEP=217.6 sbatch hpc/benchmark.sbatch"
exit $RC
