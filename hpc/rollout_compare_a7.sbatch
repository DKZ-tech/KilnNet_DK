#!/bin/bash
#SBATCH --job-name=kiln-cmp-a7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --error=hpc/logs/%x-%j.err
# ============================================================================
# hpc/rollout_compare_a7.sbatch —— 单独产出 A7（本文方法）档的 rollout pkl
# ----------------------------------------------------------------------------
# 与 hpc/rollout_compare_a0_a5.sbatch 同一套产物目录，供
# tools/render_a0_vs_a7_compare.py 生成汇报用的 A0 vs A7 对比 GIF：
#   result/ablation_compare/A7_s42_rollout.pkl
# 用 result/b_series_v2/B5l_s42/best.pth（k=8, batch=1, last_only）权重。
#
# 提交：
#   sbatch hpc/rollout_compare_a7.sbatch
# 若 GPU 分区排队严重，这是一个轻量 CPU 推理任务（单次 rollout 仅需数分钟，
# 见 README/论文正文关于 CPU 推理的说明），也可以直接在登录节点前台跑：
#   source hpc/env.sh && python rollout_kiln.py --ckpt result/b_series_v2/B5l_s42/best.pth \
#       --dataset $DATASET --split test --rollout_steps 100 --integrator auto \
#       --out result/ablation_compare/A7_s42_rollout.pkl \
#       --metrics result/ablation_compare/A7_s42_rollout_metrics.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

OUT_SUB="$PROJECT_DIR/result/ablation_compare"
mkdir -p "$OUT_SUB"

CKPT="$PROJECT_DIR/result/b_series_v2/B5l_s42/best.pth"
if [ ! -f "$CKPT" ]; then
    echo "❌ 找不到 checkpoint: $CKPT"
    exit 1
fi

echo "===== rollout: A7 (B5l_s42, k=8/batch=1/last_only) ====="
$PYTHON "$PROJECT_DIR/rollout_kiln.py" \
    --ckpt "$CKPT" \
    --dataset "$DATASET" \
    --split test \
    --rollout_steps 100 \
    --integrator auto \
    --out "$OUT_SUB/A7_s42_rollout.pkl" \
    --metrics "$OUT_SUB/A7_s42_rollout_metrics.json"

echo "完成。产物在 $OUT_SUB/"
