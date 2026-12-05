#!/bin/bash
#SBATCH --job-name=kiln-cmp-a0a5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --error=hpc/logs/%x-%j.err
# ============================================================================
# hpc/rollout_compare_a0_a5.sbatch —— 单独产出 A0/A5 两档的 rollout pkl
# ----------------------------------------------------------------------------
# 不覆盖 result/kiln_rollout.pkl（主模型那份），各自存到独立文件：
#   result/ablation_compare/A0_s42_rollout.pkl
#   result/ablation_compare/A5_s42_rollout.pkl
# 用各档 result/ablation/<ARM>_s42/best.pth 权重，积分格式按 checkpoint 自动判定。
#
# 提交：
#   sbatch hpc/rollout_compare_a0_a5.sbatch
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

OUT_SUB="$PROJECT_DIR/result/ablation_compare"
mkdir -p "$OUT_SUB"

for ARM in A0 A5; do
    CKPT="$PROJECT_DIR/result/ablation/${ARM}_s42/best.pth"
    if [ ! -f "$CKPT" ]; then
        echo "❌ 找不到 checkpoint: $CKPT（该档可能用了别的 seed 目录名）"
        continue
    fi
    echo "===== rollout: $ARM ($CKPT) ====="
    $PYTHON "$PROJECT_DIR/rollout_kiln.py" \
        --ckpt "$CKPT" \
        --dataset "$DATASET" \
        --split test \
        --rollout_steps 100 \
        --integrator auto \
        --out "$OUT_SUB/${ARM}_s42_rollout.pkl" \
        --metrics "$OUT_SUB/${ARM}_s42_rollout_metrics.json"
done

echo "完成。产物在 $OUT_SUB/"
