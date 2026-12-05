#!/bin/bash
#SBATCH --job-name=kiln-bser
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-55
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/b_series.sbatch —— 通用稳定性手段对照（B 系列）
# ----------------------------------------------------------------------------
# 动机：论文 A0–A6 六种约束全部是**空间约束**。审稿人必然追问：结论会不会
# 只是因为没做 MGN 社区公认的时间层面手段？本系列直接检验。
#
# 首次提交（job 6331363）的教训：k 步展开会把 k 个计算图全部留在显存里，
# 显存占用约为单步的 k 倍。固定 batch=8 时 B1/B2 成功、B3/B4/B5 全部
# CUDA OOM（V100 16 GB）。因此展开档必须缩小 batch。
#
# 但只缩小 batch 会引入混淆：k=4 用 batch=2、k=8 用 batch=1，而基线 A0 是
# batch=8——此时"展开训练"与"batch 变小"两个因素混在一起，无法归因。
# 因此为每个展开档配一个**同 batch 的单步控制组**（后缀 c），用档内配对
# （B3 vs B3c 等）隔离展开训练本身的净效应。
#
# 档位设计（每档 7 种子，42–48）：
#   B1  noise=0.0      batch=8   关闭输入噪声
#   B2  noise=0.1      batch=8   5 倍强噪声
#   B3  k=2            batch=4   两步展开
#   B3c k=1            batch=4   两步展开的配对控制
#   B4  k=4            batch=2
#   B4c k=1            batch=2
#   B5  k=8            batch=1
#   B5c k=1            batch=1
#
# 判读：
#   · B3 < A0 且 B3 ≈ B3c → 展开训练无效，降到 batch 的损失也无效
#   · B3 明显优于 B3c     → 展开训练本身有用，A0 的批次未捕获该效应
#   · 全部不优于 A0        → 训练目标层面的通用手段亦无效
#
# 数组：0-6→B1，7-13→B2，14-20→B3，21-27→B3c，28-34→B4，
#       35-41→B4c，42-48→B5，49-55→B5c
# 已完成的任务会自动跳过（见下方 metrics_test.json 检查）。
# 建议提交：sbatch --array=14-55 hpc/b_series.sbatch
# 产物：result/b_series/{ARM}_s{SEED}/best.pth + metrics_{test,valid}.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CONFIGS=(B1 B2 B3 B3c B4 B4c B5 B5c)
SEEDS=(42 43 44 45 46 47 48)
NSEED=${#SEEDS[@]}

IDX=${SLURM_ARRAY_TASK_ID:-0}
CIDX=$(( IDX / NSEED ))
SIDX=$(( IDX % NSEED ))
ARM=${CONFIGS[$CIDX]}
SEED_ONE=${SEEDS[$SIDX]}

OUT_B="$PROJECT_DIR/result/b_series/${ARM}_s${SEED_ONE}"
mkdir -p "$OUT_B"

if [ -f "$OUT_B/metrics_test.json" ]; then
    echo "⏭ $ARM s$SEED_ONE 已完成，跳过"
    exit 0
fi

EXTRA=()
BATCH=8
case "$ARM" in
  B1)  EXTRA=(--noise 0.0) ;;
  B2)  EXTRA=(--noise 0.1) ;;
  B3)  EXTRA=(--noise 0.02 --train_rollout_k 2); BATCH=4 ;;
  B3c) EXTRA=(--noise 0.02);                      BATCH=4 ;;
  B4)  EXTRA=(--noise 0.02 --train_rollout_k 4); BATCH=2 ;;
  B4c) EXTRA=(--noise 0.02);                      BATCH=2 ;;
  B5)  EXTRA=(--noise 0.02 --train_rollout_k 8); BATCH=1 ;;
  B5c) EXTRA=(--noise 0.02);                      BATCH=1 ;;
  *)   echo "❌ 未知档位 $ARM"; exit 1 ;;
esac

echo "===== B 系列  档=$ARM seed=$SEED_ONE  (array $IDX) ====="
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
        --tag "${ARM}_s${SEED_ONE}" \
        --out "$OUT_B/metrics_${SPLIT}.json"
done

echo "===== 档=$ARM seed=$SEED_ONE 结束 ====="
date
