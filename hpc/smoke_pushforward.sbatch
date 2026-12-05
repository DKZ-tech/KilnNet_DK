#!/bin/bash
#SBATCH --job-name=kiln-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --array=0-1
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/smoke_pushforward.sbatch —— 冒烟测试：验证修正后的两种 pushforward
# 模式（detach_all / last_only）能跑通、不报错、不出 NaN（方案 M1）。
# 不追求收敛，只验证正确性。每个数组任务 2 epoch，几分钟内应结束。
# 数组：0 -> detach_all（batch=4, k=2），1 -> last_only（batch=4, k=2）
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

MODES=(detach_all last_only)
IDX=${SLURM_ARRAY_TASK_ID:-0}
MODE=${MODES[$IDX]}

OUT="$PROJECT_DIR/result/smoke_pushforward_${MODE}"
mkdir -p "$OUT"

echo "===== 冒烟测试  pushforward_mode=$MODE ====="
date

$PYTHON "$PROJECT_DIR/train_kiln_full.py" \
    --dataset "$DATASET" \
    --batch 4 \
    --epochs 2 \
    --eval_every 1 \
    --patience 2 \
    --train_rollout_k 2 \
    --pushforward_mode "$MODE" \
    --ckpt "$OUT/ckpt.pth" \
    --best_ckpt "$OUT/best.pth"

RC=$?
echo "退出码: $RC"
date
echo "===== 冒烟测试结束  pushforward_mode=$MODE ====="
