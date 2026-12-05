#!/bin/bash
#SBATCH --job-name=kiln-train
#SBATCH --partition=gpu                     # ULHPC=Iris 集群的 gpu 分区
#SBATCH --gres=gpu:volta:1                  # Iris V100 (volta) SXM2 32GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --error=hpc/logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
# ============================================================================
# hpc/train.sbatch —— 单次完整训练（创新栈全开，用于产出论文主模型）
# ----------------------------------------------------------------------------
# 提交：
#   sbatch hpc/train.sbatch
#   sbatch --export=ALL,EPOCHS=500,SEED=7 hpc/train.sbatch
#
# 训练配置 = 消融矩阵 A5（积分守恒 + 源项监督 + 源项一致性）；
#            若想跑 A6（加 AB2），把下面的 INTEGRATOR/AB2_TARGET 打开即可。
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

# ---- 训练超参（可用 sbatch --export 覆盖）----
SEED="${SEED:-42}"
INTEGRATOR="${INTEGRATOR:-euler}"     # euler | ab2   （A6 档用 ab2）
AB2_TARGET="${AB2_TARGET:-centered}"  # ab2 时的训练目标口径

CKPT_DIR="$PROJECT_DIR/checkpoint/hpc"
mkdir -p "$CKPT_DIR"

echo "===== 开始训练 ====="
date

$PYTHON "$PROJECT_DIR/train_kiln_full.py" \
    --dataset "$DATASET" \
    --batch "$BATCH" \
    --epochs "$EPOCHS" \
    --lr 1e-4 \
    --noise 2e-2 \
    --patience 40 \
    --eval_every 2 \
    --seed "$SEED" \
    --ckpt "$CKPT_DIR/kiln_ckpt.pth" \
    --best_ckpt "$CKPT_DIR/kiln_best.pth" \
    --phys_log "$CKPT_DIR/phys_log.csv" \
    --integrator "$INTEGRATOR" \
    --ab2_target "$AB2_TARGET" \
    --phys_form integral \
    --wc_int 1e-3 \
    --we_int 0.0 \
    --phys_robust huber --huber_k 3.0 --phys_warmup 5 \
    --source_term \
    --w_src_sup 1.0 --w_src_cons 1e-2 \
    --src_hidden 128 --src_depth 4 \
    --src_pretrain_steps 4000 --src_pretrain_frames 120 --src_stats_frames 120

RC=$?
echo "===== 训练结束 (exit=$RC) ====="
date

# ---- 训练完自动评估（valid + test，含 50 步 rollout 与守恒/源项指标）----
if [ "$RC" -eq 0 ]; then
    for sp in valid test; do
        $PYTHON "$PROJECT_DIR/evaluate_kiln.py" \
            --ckpt "$CKPT_DIR/kiln_best.pth" \
            --dataset "$DATASET" --split "$sp" \
            --rollout_steps "$ROLLOUT_STEPS" \
            --tag "hpc_${INTEGRATOR}" \
            --out "$CKPT_DIR/metrics_${sp}.json" \
            --source_r2
    done
fi

echo "产物："
ls -lh "$CKPT_DIR" || true
