#!/bin/bash
#SBATCH --job-name=kiln-phb
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --array=0-27
#SBATCH --output=hpc/logs/%x-%a-%j.out
#SBATCH --error=hpc/logs/%x-%a-%j.err
# ============================================================================
# hpc/b_series_phaseb.sbatch —— 阶段 B 稳定性扫描（k/batch 拆解）
# ----------------------------------------------------------------------------
# 背景：阶段 A（result/b_series_v2/）已确认 last_only 标准 pushforward
# trick 在 k=8/batch=1 显著优于 A0 与零参数基线、且不再两极分化
# （detach_all 仍两极分化，last_only 才是关键机制）。本轮只用 last_only，
# 目的是把 k 的剂量效应曲线描细，并拆解 k 与 batch 的耦合。
# 详见 docs/研究方案_诊断转方法_v1.md 第 4.1 节。
#
# 新增 4 档（7 种子 42-48）：
#   B6l  k=3   batch=4   填补 k=2(有害)→k=4(转为有益) 之间的转折点
#   B7l  k=6   batch=2   填补 k=4(小幅有益)→k=8(质变) 之间的曲线
#   B8l  k=16  batch=1   收益是否随 k 继续增长，还是 k=8 已饱和
#   B9l  k=8   batch=2   对照 B5l(k=8,batch=1)，拆解 k 与 batch 的贡献
#
# 全部 pushforward_mode=last_only（阶段 A 已确认 detach_all 不再纳入）。
#
# 数组：0-6→B6l，7-13→B7l，14-20→B8l，21-27→B9l
# 已完成的任务会自动跳过。
# 产物：result/b_series_phaseb/{ARM}_s{SEED}/best.pth + metrics_{test,valid}.json
# 不覆盖 result/b_series_v2/。
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CONFIGS=(B6l B7l B8l B9l)
SEEDS=(42 43 44 45 46 47 48)
NSEED=${#SEEDS[@]}

IDX=${SLURM_ARRAY_TASK_ID:-0}
CIDX=$(( IDX / NSEED ))
SIDX=$(( IDX % NSEED ))
ARM=${CONFIGS[$CIDX]}
SEED_ONE=${SEEDS[$SIDX]}

OUT_B="$PROJECT_DIR/result/b_series_phaseb/${ARM}_s${SEED_ONE}"
mkdir -p "$OUT_B"

if [ -f "$OUT_B/metrics_test.json" ]; then
    echo "⏭ $ARM s$SEED_ONE 已完成，跳过"
    exit 0
fi

EXTRA=()
BATCH=1
case "$ARM" in
  B6l) EXTRA=(--noise 0.02 --train_rollout_k 3  --pushforward_mode last_only); BATCH=4 ;;
  B7l) EXTRA=(--noise 0.02 --train_rollout_k 6  --pushforward_mode last_only); BATCH=2 ;;
  B8l) EXTRA=(--noise 0.02 --train_rollout_k 16 --pushforward_mode last_only); BATCH=1 ;;
  B9l) EXTRA=(--noise 0.02 --train_rollout_k 8  --pushforward_mode last_only); BATCH=2 ;;
  *)   echo "❌ 未知档位 $ARM"; exit 1 ;;
esac

echo "===== 阶段B稳定性扫描  档=$ARM seed=$SEED_ONE  (array $IDX) ====="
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
