#!/bin/bash
#SBATCH --job-name=kiln-interv5
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-34
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/intervention_rest.sbatch —— 干预实验补齐 A1–A5（中段五档）
# ----------------------------------------------------------------------------
# A0（误差最低）与 A6（误差最高）各 7 个种子已完成，随机策略在 126 对匹配
# 对照中胜出 120 对。剩下的疑问是：这个结论是否只在两个极端成立？
#
# 若中段五档同样呈现"随机优于高梯度"，则"梯度放大不是因果杠杆"这一否证
# 从两端外推到全档，可直接写进结论；若中段出现高梯度策略占优，则说明因果
# 效应与约束形式有关，论文的机制表述需要限定。
#
# 数组：0-6→A1×7种子，7-13→A2，14-20→A3，21-27→A4，28-34→A5
# 每档每种子 28 次 rollout（1 基线 + 3 策略 × 3 比例 × 3 强度）。
#
# 用 batch（CPU）分区：图仅 5,066 节点，GPU 排队远超计算时间本身。
#
# 提交：sbatch hpc/intervention_rest.sbatch
# 产物：result/intervention/{ARM}_s{SEED}.json（与已有文件同目录，汇总脚本自动收录）
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

export CUDA_VISIBLE_DEVICES=""

ARMS=(A1 A1 A1 A1 A1 A1 A1
      A2 A2 A2 A2 A2 A2 A2
      A3 A3 A3 A3 A3 A3 A3
      A4 A4 A4 A4 A4 A4 A4
      A5 A5 A5 A5 A5 A5 A5)
SEEDS=(42 43 44 45 46 47 48
       42 43 44 45 46 47 48
       42 43 44 45 46 47 48
       42 43 44 45 46 47 48
       42 43 44 45 46 47 48)

IDX=${SLURM_ARRAY_TASK_ID:-0}
ARM=${ARMS[$IDX]}
SEED_ONE=${SEEDS[$IDX]}

OUT_INTERV="$PROJECT_DIR/result/intervention"
mkdir -p "$OUT_INTERV"

CKPT="$PROJECT_DIR/result/ablation/${ARM}_s${SEED_ONE}/best.pth"
if [ ! -f "$CKPT" ]; then
    echo "❌ 检查点不存在：$CKPT"
    exit 1
fi

echo "===== 干预(中段补齐)  档=$ARM seed=$SEED_ONE  (array $IDX) ====="
date

$PYTHON "$PROJECT_DIR/intervene_gradient.py" \
    --ckpt "$CKPT" \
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
