#!/bin/bash
#SBATCH --job-name=kiln-combo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-20
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/b_series_combo.sbatch —— A7（多步展开训练）与 A1/A3/A5（物理约束）结合
# ----------------------------------------------------------------------------
# 背景：docs/研究方案_A7与物理约束结合_v1.md。这是对现有成果的进一步探索
# 延展，不覆盖任何已有产物——写入全新目录 result/b_series_combo/，用全新
# 档名 C-A1/C-A3/C-A5，不与 result/b_series_v2/、result/b_series_phaseb/
# 的任何档位重名。D2 冒烟测试已于 2026-12-01 通过（2 epoch 跑通，cont/mom/
# energy 残差输出合理非 None 数值，无 NaN）。
#
# 全部三档固定 A7 的推荐默认配置：k=8, batch=1, pushforward_mode=last_only，
# 叠加三种有代表性的单帧约束（覆盖 A1/A3/A5 三种不同设计思路）：
#   C-A1  逐点强形式（标准 MSE 归约，对应 A1）
#   C-A3  控制体积分守恒（对应 A3）
#   C-A5  控制体积分守恒 + 源项一致性耦合（对应 A5）
#
# 数组：0-6→C-A1，7-13→C-A3，14-20→C-A5；每档 7 种子（42-48）。
# 已完成的任务会自动跳过。
# 产物：result/b_series_combo/{ARM}_s{SEED}/best.pth + metrics_{test,valid}.json
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CONFIGS=(C-A1 C-A3 C-A5)
SEEDS=(42 43 44 45 46 47 48)
NSEED=${#SEEDS[@]}

IDX=${SLURM_ARRAY_TASK_ID:-0}
CIDX=$(( IDX / NSEED ))
SIDX=$(( IDX % NSEED ))
ARM=${CONFIGS[$CIDX]}
SEED_ONE=${SEEDS[$SIDX]}

OUT_B="$PROJECT_DIR/result/b_series_combo/${ARM}_s${SEED_ONE}"
mkdir -p "$OUT_B"

if [ -f "$OUT_B/metrics_test.json" ]; then
    echo "⏭ $ARM s$SEED_ONE 已完成，跳过"
    exit 0
fi

# 与 A7（B5l，k=8,batch=1,last_only）同口径的展开训练参数
ROLLOUT_ARGS=(--noise 0.02 --train_rollout_k 8 --pushforward_mode last_only)
BATCH=1

# 物理约束参数取自 run_ablation.py 的 'formal' 预设（与 A1/A3/A5 完全一致的数值）
case "$ARM" in
  C-A1)
    PHYS_ARGS=(--phys_form pointwise --phys_robust none
               --w_cont 1e-3 --w_mom 1e-2 --w_energy 1e-3 --phys_warmup 10)
    ;;
  C-A3)
    PHYS_ARGS=(--phys_form integral --wc_int 1e-3
               --phys_robust huber --huber_k 3.0 --trim_ratio 0.05
               --phys_warmup 10)
    ;;
  C-A5)
    PHYS_ARGS=(--phys_form integral --wc_int 1e-3
               --phys_robust huber --huber_k 3.0 --trim_ratio 0.05
               --phys_warmup 10
               --source_term --w_src_sup 1.0 --w_src_cons 1e-2
               --src_hidden 128 --src_depth 4 --src_lr 1e-3
               --src_pretrain_steps 6000 --src_pretrain_frames 160
               --src_stats_frames 160)
    ;;
  *)
    echo "❌ 未知档位 $ARM"; exit 1 ;;
esac

echo "===== A7+物理约束结合  档=$ARM seed=$SEED_ONE  (array $IDX) ====="
echo "展开训练参数: ${ROLLOUT_ARGS[*]}   batch=$BATCH"
echo "物理约束参数: ${PHYS_ARGS[*]}"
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
    "${ROLLOUT_ARGS[@]}" \
    "${PHYS_ARGS[@]}"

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
