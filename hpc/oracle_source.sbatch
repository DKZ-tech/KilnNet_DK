#!/bin/bash
#SBATCH --job-name=kiln-oracle
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/oracle_source.sbatch —— oracle 源项注入实验
# ----------------------------------------------------------------------------
# 把真值场反解的源项直接注入 rollout，判断"源项缺失"是否真的是外推失效
# 的主因。这是任何学习型源项的信息上界：若 oracle 都无效，A4/A5 的负结果
# 不能归因于源项网络学得不好。
#
# 数组 0-3 → A0 s42, A0 s43, A6 s42, A6 s43
# （覆盖误差最低与最高的两档，各 2 个种子，足以判断方向）
#
# 提交：sbatch hpc/oracle_source.sbatch
# 产物：result/oracle_source/{ARM}_s{SEED}.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"
export CUDA_VISIBLE_DEVICES=""

SPECS=("A0 42" "A0 43" "A6 42" "A6 43")
IDX=${SLURM_ARRAY_TASK_ID:-0}
set -- ${SPECS[$IDX]}
ARM=$1
SEED_ONE=$2

mkdir -p "$PROJECT_DIR/result/oracle_source"

echo "===== oracle 源项  档=$ARM seed=$SEED_ONE  (array $IDX) ====="
date

$PYTHON "$PROJECT_DIR/oracle_source_rollout.py" \
    --arm "$ARM" --seed "$SEED_ONE" \
    --dataset "$DATASET" \
    --split test \
    --steps 100 \
    --out "$PROJECT_DIR/result/oracle_source/${ARM}_s${SEED_ONE}.json"

RC=$?
echo "===== 档=$ARM seed=$SEED_ONE 结束 (exit=$RC) ====="
date
exit $RC
