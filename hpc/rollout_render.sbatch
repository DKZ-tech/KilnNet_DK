#!/bin/bash
#SBATCH --job-name=kiln-render
#SBATCH --partition=gpu                     # ⚠ 按集群改；纯出图其实 CPU 也够
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --error=hpc/logs/%x-%j.err
# ============================================================================
# hpc/rollout_render.sbatch —— 自回归 rollout + 对比 GIF（论文图/视频素材）
# ----------------------------------------------------------------------------
# 提交：
#   sbatch hpc/rollout_render.sbatch
#   sbatch --export=ALL,CKPT=checkpoint/hpc/kiln_best.pth,STEPS=100 \
#          hpc/rollout_render.sbatch
#
# 产物：
#   result/kiln_rollout.pkl                     预测/真值数组
#   videos/kiln_rollout_temperature.gif         温度场 真值|预测|误差
#   videos/kiln_rollout_velocity.gif            速度场 同上
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CKPT="${CKPT:-$PROJECT_DIR/checkpoint/hpc/kiln_best.pth}"
STEPS="${STEPS:-100}"
SPLIT="${SPLIT:-test}"

if [ ! -f "$CKPT" ]; then
    echo "❌ 找不到 checkpoint: $CKPT"
    echo "   先跑 sbatch hpc/train.sbatch，或用 CKPT=... 指定路径"
    exit 1
fi

mkdir -p "$PROJECT_DIR/result" "$PROJECT_DIR/videos"

echo "===== rollout（积分格式由 checkpoint 自动读取）====="
$PYTHON "$PROJECT_DIR/rollout_kiln.py" \
    --ckpt "$CKPT" \
    --dataset "$DATASET" \
    --split "$SPLIT" \
    --rollout_steps "$STEPS" \
    --integrator auto \
    --out "$PROJECT_DIR/result/kiln_rollout.pkl" \
    --metrics "$PROJECT_DIR/result/rollout_metrics.json"

echo ""
echo "===== 出图：温度场 ====="
$PYTHON "$PROJECT_DIR/tools/render_kiln.py" \
    --result "$PROJECT_DIR/result/kiln_rollout.pkl" \
    --field temperature

echo ""
echo "===== 出图：速度场 ====="
$PYTHON "$PROJECT_DIR/tools/render_kiln.py" \
    --result "$PROJECT_DIR/result/kiln_rollout.pkl" \
    --field velocity

echo ""
echo "===== 产物 ====="
ls -lh "$PROJECT_DIR/videos" || true
ls -lh "$PROJECT_DIR/result"/*.json || true
