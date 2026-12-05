#!/bin/bash
#SBATCH --job-name=kiln-bdiag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-41
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/b_series_diag.sbatch —— B3/B3c/B4/B4c/B5/B5c 诊断重跑（仅为留存逐epoch日志）
#
# 背景：result/b_series/{B3,B3c,B4,B4c,B5,B5c}_s* 的 metrics_test.json 已存在
# 且数值已核实无误，不需要、也不应该被覆盖。但这 6 档"首次提交"时因显存
# OOM 失败（hpc/logs 里只留下 0-epoch 的失败日志），而真正跑出现有 checkpoint
# 的那次成功重跑没有在任何地方留下 stdout —— 逐 epoch 训练曲线证据缺失。
#
# 本脚本不读写 result/b_series/，只写到 result/b_series_diag/，目的仅是
# 用完全相同的超参数（batch/noise/k/lr/patience/种子）重跑一遍，把这次的
# stdout 日志留在 hpc/logs 里，供论文"机制"部分核查训练动力学。
# 不覆盖、不污染已发表的 Table 5 数值来源。
#
# 数组：0-6→B3, 7-13→B3c, 14-20→B4, 21-27→B4c, 28-34→B5, 35-41→B5c
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CONFIGS=(B3 B3c B4 B4c B5 B5c)
SEEDS=(42 43 44 45 46 47 48)
NSEED=${#SEEDS[@]}

IDX=${SLURM_ARRAY_TASK_ID:-0}
CIDX=$(( IDX / NSEED ))
SIDX=$(( IDX % NSEED ))
ARM=${CONFIGS[$CIDX]}
SEED_ONE=${SEEDS[$SIDX]}

OUT_B="$PROJECT_DIR/result/b_series_diag/${ARM}_s${SEED_ONE}"
mkdir -p "$OUT_B"

if [ -f "$OUT_B/metrics_test.json" ]; then
    echo "⏭ $ARM s$SEED_ONE 诊断重跑已完成，跳过"
    exit 0
fi

EXTRA=()
case "$ARM" in
  B3)  EXTRA=(--noise 0.02 --train_rollout_k 2); BATCH=4 ;;
  B3c) EXTRA=(--noise 0.02);                      BATCH=4 ;;
  B4)  EXTRA=(--noise 0.02 --train_rollout_k 4); BATCH=2 ;;
  B4c) EXTRA=(--noise 0.02);                      BATCH=2 ;;
  B5)  EXTRA=(--noise 0.02 --train_rollout_k 8); BATCH=1 ;;
  B5c) EXTRA=(--noise 0.02);                      BATCH=1 ;;
  *)   echo "❌ 未知档位 $ARM"; exit 1 ;;
esac

echo "===== B诊断重跑  档=$ARM seed=$SEED_ONE  (array $IDX) ====="
echo "额外参数: ${EXTRA[*]}   batch=$BATCH"
date

$PYTHON "$PROJECT_DIR/train_kiln_full.py" \
    --dataset "$DATASET" \
    --batch "$BATCH" \
    --epochs 600 \
    --lr 1e-4 \
    --patience 60 \
    --eval_every 5 \
    --seed "$SEED_ONE" \
    --ckpt "$OUT_B/ckpt.pth" \
    --best_ckpt "$OUT_B/best.pth" \
    "${EXTRA[@]}"

RC=$?
if [ $RC -ne 0 ]; then
    echo "❌ 训练失败 (exit=$RC)"
    exit $RC
fi

for SPLIT in valid test; do
    $PYTHON "$PROJECT_DIR/evaluate_kiln.py" \
        --ckpt "$OUT_B/best.pth" \
        --dataset "$DATASET" \
        --split "$SPLIT" \
        --rollout_steps 100 \
        --tag "${ARM}_s${SEED_ONE}_diag" \
        --out "$OUT_B/metrics_${SPLIT}.json"
done

echo "===== 档=$ARM seed=$SEED_ONE 诊断重跑结束 ====="
date
