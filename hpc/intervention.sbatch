#!/bin/bash
#SBATCH --job-name=kiln-interv
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
#SBATCH --array=0-1
# ============================================================================
# hpc/intervention.sbatch —— 梯度干预实验（因果检验）
# ----------------------------------------------------------------------------
# 在 rollout 中对选定节点施加局部阻尼，检验"抑制梯度放大能否降低误差"。
# 三种策略（high / low / random）× 三档比例 × 三档强度 = 27 次 rollout/档，
# 外加 1 次无干预基线，共 28 次，每次 100 步。
#
# 数组 0 → A0 (基线，误差最低)；1 → A6 (AB2，误差最高)
#
# 为什么用 CPU 分区：图仅 5,066 节点，CPU 单次 rollout 约 2–4 分钟，
# 而 GPU 分区排队可达十余小时。实测 CPU 冒烟 20 步仅 29 秒。
#
# 判据：只有当 high 组的末段误差显著下降、而 low/random 组基本不变时，
#       梯度放大才处于因果路径上。若三者相近，则梯度放大只是伴随现象。
#
# 提交：sbatch hpc/intervention.sbatch
# 产物：result/intervention/{ARM}_s42.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

# 强制走 CPU（batch 分区无 GPU，且 checkpoint 加载已支持 map_location）
export CUDA_VISIBLE_DEVICES=""

SPECS=("A0 42" "A6 42")
IDX=${SLURM_ARRAY_TASK_ID:-0}
set -- ${SPECS[$IDX]}
ARM=$1
SEED=$2

OUT_INTERV="$PROJECT_DIR/result/intervention"
mkdir -p "$OUT_INTERV"

echo "===== 梯度干预  档=$ARM seed=$SEED  (array $IDX) ====="
date

$PYTHON "$PROJECT_DIR/intervene_gradient.py" \
    --ckpt "$OUT_DIR/${ARM}_s${SEED}/best.pth" \
    --dataset "$DATASET" \
    --split test \
    --steps 100 \
    --ring 1 \
    --policies high low random \
    --fractions 0.05 0.1 0.2 \
    --alphas 0.2 0.5 0.8 \
    --seed 0 \
    --out "$OUT_INTERV/${ARM}_s${SEED}.json"

RC=$?
echo "===== 档=$ARM seed=$SEED 结束 (exit=$RC) ====="
date
exit $RC
