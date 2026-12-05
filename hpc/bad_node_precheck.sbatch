#!/bin/bash
#SBATCH --job-name=kiln-precheck
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
#SBATCH --array=0-20
# ============================================================================
# hpc/bad_node_precheck.sbatch —— 坏点主导假设的零成本预检（文档 §0）
# ----------------------------------------------------------------------------
# 不改任何模型，只对现有 A0/A1/A2 检查点做 100 步 rollout，把末段误差
# 分解到"真值场坏点"与"好点"，判断坏点主导假设是否值得投入训练实验。
#
# 数组 0-6  → A0 s42..s48
# 数组 7-13 → A1 s42..s48
# 数组 14-20 → A2 s42..s48
#
# 判读（文档 §0）：
#   · 约束档的劣化几乎全落在坏点 → 坏点主导很可能成立，值得上 B 系列训练
#   · 好点上也明显劣化 → 坏点只是部分原因，降维不闭合独立起作用
#
# 提交：sbatch hpc/bad_node_precheck.sbatch
# 产物：result/bad_nodes/precheck_{ARM}_s{SEED}.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"
export CUDA_VISIBLE_DEVICES=""

ARMS=(A0 A0 A0 A0 A0 A0 A0 A1 A1 A1 A1 A1 A1 A1 A2 A2 A2 A2 A2 A2 A2)
SEEDS=(42 43 44 45 46 47 48 42 43 44 45 46 47 48 42 43 44 45 46 47 48)

IDX=${SLURM_ARRAY_TASK_ID:-0}
ARM=${ARMS[$IDX]}
SEED=${SEEDS[$IDX]}

echo "===== 坏点预检  档=$ARM seed=$SEED  (array $IDX) ====="
date

$PYTHON "$PROJECT_DIR/bad_node_precheck.py" \
    --arm "$ARM" --seed "$SEED" \
    --dataset "$DATASET" \
    --split test \
    --steps 100

RC=$?
echo "===== 档=$ARM seed=$SEED 结束 (exit=$RC) ====="
date
exit $RC
