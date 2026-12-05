#!/bin/bash
#SBATCH --job-name=kiln-interv7
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-13
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/intervention_multiseed.sbatch —— 干预实验的多种子补齐
# ----------------------------------------------------------------------------
# 第 3.4 节的"18 组匹配配置中随机策略全胜"是全文因果否证的核心证据，
# 但目前只有 A0/A6 各一个种子。本脚本补齐到 7 个种子：18 组 → 126 组。
#
# 数组 0-6  → A0 s42..s48
# 数组 7-13 → A6 s42..s48
#
# 为什么用 batch（CPU）分区：图仅 5,066 节点，单档单种子 28 次 rollout 约
# 2–4 分钟，GPU 分区排队远超此时间。且 batch 分区随提交随跑。
#
# 提交：sbatch hpc/intervention_multiseed.sbatch
# 产物：result/intervention/{ARM}_s{SEED}.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

export CUDA_VISIBLE_DEVICES=""

ARMS=(A0 A0 A0 A0 A0 A0 A0 A6 A6 A6 A6 A6 A6 A6)
SEEDS=(42 43 44 45 46 47 48 42 43 44 45 46 47 48)

IDX=${SLURM_ARRAY_TASK_ID:-0}
ARM=${ARMS[$IDX]}
SEED_ONE=${SEEDS[$IDX]}

OUT_INTERV="$PROJECT_DIR/result/intervention"
mkdir -p "$OUT_INTERV"

echo "===== 干预(多种子)  档=$ARM seed=$SEED_ONE  (array $IDX) ====="
date

$PYTHON "$PROJECT_DIR/intervene_gradient.py" \
    --ckpt "$PROJECT_DIR/result/ablation/${ARM}_s${SEED_ONE}/best.pth" \
    --dataset "$DATASET" \
    --split test \
    --steps 100 \
    --ring 1 \
    --policies high low random \
    --fractions 0.05 0.1 0.2 \
    --alphas 0.2 0.5 0.8 \
    --seed 0 \
    --out "$OUT_INTERV/${ARM}_s${SEED_ONE}.json"

RC=$?
echo "===== 档=$ARM seed=$SEED_ONE 结束 (exit=$RC) ====="
date
exit $RC
