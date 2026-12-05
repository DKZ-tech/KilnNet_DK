#!/bin/bash
#SBATCH --job-name=kiln-bsr2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-62
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/b_series_v2.sbatch —— B 系列重验（修正 pushforward 梯度缺陷后）
# ----------------------------------------------------------------------------
# 背景：原始 B 系列（hpc/b_series.sbatch, result/b_series/）的 compute_loss_
# multistep 在写回下一步输入前没有 detach，梯度穿透全部 k 步（k=8 时约
# 120 层深计算图），不是标准 pushforward trick（Brandstetter et al.,
# ICLR 2022）。这很可能是原始 B3（7 个种子全部卡在训练早期）、B5（两极
# 分化）失败的真正原因。详见 docs/研究方案_诊断转方法_v1.md 第 2 节。
#
# train_kiln_full.py 已修复（2026-11-25），新增 --pushforward_mode：
#   detach_all = 每步都计损失，但 detach 后再写回下一步（温和修正）
#   last_only  = 标准 pushforward trick，前 k-1 步纯无梯度前向，只在
#                最后一步计损失与回传梯度
# 冒烟测试（job 6410766，k=2/batch=4/2 epoch）两种模式均跑通、损失正常
# 下降、无 NaN；last_only 第一个 epoch 的 val_loss 明显更低。
#
# 本脚本不改动、不覆盖 result/b_series/（原始数据保留作为论文 v5 的既有
# 结果），写入独立目录 result/b_series_v2/。
#
# 档位设计（每档 7 种子，42–48）：
#   B3d  k=2  batch=4  pushforward_mode=detach_all
#   B3l  k=2  batch=4  pushforward_mode=last_only
#   B4d  k=4  batch=2  pushforward_mode=detach_all
#   B4l  k=4  batch=2  pushforward_mode=last_only
#   B5d  k=8  batch=1  pushforward_mode=detach_all
#   B5l  k=8  batch=1  pushforward_mode=last_only
#   B3c  k=1  batch=4  单步控制（k=1 时两种 mode 数学等价，只跑一次）
#   B4c  k=1  batch=2  同上
#   B5c  k=1  batch=1  同上
#
# 判读（见研究方案第 3 节阶段 A 判读表）：
#   · 任一 *l 或 *d 档的 100 步 RMSE_T 显著优于 A0（103.92±7.97 K）与
#     零参数基线（持续不变 42.57 K、均值漂移 21.43–30.35 K），且 7 个
#     种子不再两极分化 → 展开训练是真正有效的新方法基座，进入阶段 B。
#   · 仍然无效或不稳定 → 保留"训练目标层面手段无效"结论，进入阶段 C。
#
# 数组：0-6→B3d，7-13→B3l，14-20→B4d，21-27→B4l，28-34→B5d，
#       35-41→B5l，42-48→B3c，49-55→B4c，56-62→B5c
# 已完成的任务会自动跳过。
# 产物：result/b_series_v2/{ARM}_s{SEED}/best.pth + metrics_{test,valid}.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CONFIGS=(B3d B3l B4d B4l B5d B5l B3c B4c B5c)
SEEDS=(42 43 44 45 46 47 48)
NSEED=${#SEEDS[@]}

IDX=${SLURM_ARRAY_TASK_ID:-0}
CIDX=$(( IDX / NSEED ))
SIDX=$(( IDX % NSEED ))
ARM=${CONFIGS[$CIDX]}
SEED_ONE=${SEEDS[$SIDX]}

OUT_B="$PROJECT_DIR/result/b_series_v2/${ARM}_s${SEED_ONE}"
mkdir -p "$OUT_B"

if [ -f "$OUT_B/metrics_test.json" ]; then
    echo "⏭ $ARM s$SEED_ONE 已完成，跳过"
    exit 0
fi

EXTRA=()
BATCH=8
case "$ARM" in
  B3d) EXTRA=(--noise 0.02 --train_rollout_k 2 --pushforward_mode detach_all); BATCH=4 ;;
  B3l) EXTRA=(--noise 0.02 --train_rollout_k 2 --pushforward_mode last_only);  BATCH=4 ;;
  B4d) EXTRA=(--noise 0.02 --train_rollout_k 4 --pushforward_mode detach_all); BATCH=2 ;;
  B4l) EXTRA=(--noise 0.02 --train_rollout_k 4 --pushforward_mode last_only);  BATCH=2 ;;
  B5d) EXTRA=(--noise 0.02 --train_rollout_k 8 --pushforward_mode detach_all); BATCH=1 ;;
  B5l) EXTRA=(--noise 0.02 --train_rollout_k 8 --pushforward_mode last_only);  BATCH=1 ;;
  B3c) EXTRA=(--noise 0.02);                                                  BATCH=4 ;;
  B4c) EXTRA=(--noise 0.02);                                                  BATCH=2 ;;
  B5c) EXTRA=(--noise 0.02);                                                  BATCH=1 ;;
  *)   echo "❌ 未知档位 $ARM"; exit 1 ;;
esac

echo "===== B 系列重验  档=$ARM seed=$SEED_ONE  (array $IDX) ====="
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
