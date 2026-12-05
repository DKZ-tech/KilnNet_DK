#!/bin/bash
#SBATCH --job-name=kiln-dump
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
#SBATCH --array=0-11
# ============================================================================
# hpc/dump_fields_ext.sbatch —— 补齐 A0/A6 的多种子逐节点场
# ----------------------------------------------------------------------------
# 现状：result/smoothness_fields/ 只有 seed 42 的 8 个 npz，正文 3.4 节的空间
#       统计因此只能靠单种子。本作业补齐 seeds 43–48，使 A0/A6 各有 7 个种子。
#
# 数组 0–11 = (A0,A6) × (43,44,45,46,47,48)
#   0→A0 s43   1→A0 s44   2→A0 s45   3→A0 s46   4→A0 s47   5→A0 s48
#   6→A6 s43   7→A6 s44   8→A6 s45   9→A6 s46  10→A6 s47  11→A6 s48
#
# 用 CPU 分区：纯推理，图仅 5,066 节点，GPU 队列等待不划算。
#
# 提交：sbatch hpc/dump_fields_ext.sbatch
# 产物：result/smoothness_fields/{ARM}_s{SEED}_step{000,032,065,099}.npz
#       result/smoothness/{ARM}_s{SEED}.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

export CUDA_VISIBLE_DEVICES=""

SPECS=("A0 43" "A0 44" "A0 45" "A0 46" "A0 47" "A0 48"
       "A6 43" "A6 44" "A6 45" "A6 46" "A6 47" "A6 48")

IDX=${SLURM_ARRAY_TASK_ID:-0}
set -- ${SPECS[$IDX]}
ARM=$1
SEED=$2

DUMP_DIR="$PROJECT_DIR/result/smoothness_fields"
mkdir -p "$DUMP_DIR"

echo "===== 场导出  档=$ARM seed=$SEED  (array $IDX) ====="
date

$PYTHON "$PROJECT_DIR/diagnose_smoothness.py" \
    --ckpt "$OUT_DIR/${ARM}_s${SEED}/best.pth" \
    --dataset "$DATASET" \
    --split test \
    --steps 100 \
    --ring 1 \
    --tag "${ARM}_s${SEED}" \
    --dump_dir "$DUMP_DIR" \
    --out "$PROJECT_DIR/result/smoothness/${ARM}_s${SEED}.json"

RC=$?
echo "===== 档=$ARM seed=$SEED 结束 (exit=$RC) ====="
date
exit $RC
