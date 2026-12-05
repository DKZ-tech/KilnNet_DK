#!/bin/bash
#SBATCH --job-name=kiln-bench
#SBATCH --partition=gpu                     # ULHPC=Iris 集群的 gpu 分区
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=hpc/logs/%x-%j.out
#SBATCH --error=hpc/logs/%x-%j.err
# ============================================================================
# hpc/benchmark.sbatch —— 推理加速比基准（论文"加速比"那一栏的数据来源）
# ----------------------------------------------------------------------------
# 为什么要在 HPC 上跑一遍：论文里引用的计时数字必须注明硬件。
# 本地 RTX 2060 与 V100 的单步耗时差 2~4 倍，正式数据用 V100 更合规。
#
# 提交：
#   mkdir -p hpc/logs
#   A1_CKPT=result/ablation/A1_s42/best.pth sbatch hpc/benchmark.sbatch
#
# 关键输入：
#   CKPT              被测权重（建议用正式消融里表现最好的那档）
#   FLUENT_SEC_PER_STEP  CFD 每时间步墙钟秒数。三种给法择一：
#       (a) 直接给数字（最准）：FLUENT_SEC_PER_STEP=217.6
#       (b) 给逐帧导出目录：  FLUENT_EXPORT_DIR=/path/to/frames
#       (c) 给 transcript：   FLUENT_LOG=fluent.trn FLUENT_STEPS=517
# ============================================================================

source "$HOME/kilnnet/hpc/env.sh"

CKPT="${CKPT:-$PROJECT_DIR/result/ablation/A0/best.pth}"
WARMUP="${WARMUP:-50}"
REPS="${REPS:-300}"
ROLLOUT_STEPS="${ROLLOUT_STEPS:-100}"
OUT_DIR_BENCH="${OUT_DIR_BENCH:-$PROJECT_DIR/result/benchmark}"

if [ ! -f "$CKPT" ]; then
    echo "❌ 找不到权重: $CKPT"
    echo "   先把消融跑完，或用 CKPT=/path/to/best.pth 指定"
    exit 1
fi

# ---- 组装 CFD 侧参数（三者择一，优先级：手工 > transcript > 导出目录）----
CFD_ARGS=""
if [ -n "$FLUENT_SEC_PER_STEP" ]; then
    CFD_ARGS="--fluent_sec_per_step $FLUENT_SEC_PER_STEP"
    echo "CFD 耗时来源: 手工指定 $FLUENT_SEC_PER_STEP s/步"
elif [ -n "$FLUENT_LOG" ]; then
    CFD_ARGS="--fluent_log $FLUENT_LOG"
    [ -n "$FLUENT_STEPS" ] && CFD_ARGS="$CFD_ARGS --fluent_steps $FLUENT_STEPS"
    echo "CFD 耗时来源: transcript $FLUENT_LOG"
elif [ -n "$FLUENT_EXPORT_DIR" ]; then
    CFD_ARGS="--fluent_export_dir $FLUENT_EXPORT_DIR"
    echo "CFD 耗时来源: 逐帧导出目录 $FLUENT_EXPORT_DIR"
else
    echo "⚠ 未提供任何 CFD 耗时来源，只输出模型侧延迟（无法算加速比）"
    echo "  用法示例："
    echo "    FLUENT_SEC_PER_STEP=217.6 sbatch hpc/benchmark.sbatch"
    echo "    FLUENT_EXPORT_DIR=~/fluent_case sbatch hpc/benchmark.sbatch"
fi

echo "===== 加速比基准开始 ====="
date
echo "CKPT=$CKPT  warmup=$WARMUP  reps=$REPS  rollout=$ROLLOUT_STEPS"

$PYTHON "$PROJECT_DIR/benchmark_speed.py" \
    --ckpt "$CKPT" \
    --dataset "$DATASET" \
    --split test \
    --warmup "$WARMUP" \
    --reps "$REPS" \
    --rollout_steps "$ROLLOUT_STEPS" \
    --out_dir "$OUT_DIR_BENCH" \
    --tag "v100_$(basename "$(dirname "$CKPT")")" \
    $CFD_ARGS

RC=$?
echo "===== 加速比基准结束 (exit=$RC) ====="
date
echo ""
echo "报告位置：$OUT_DIR_BENCH/speed_*.md （含可直接粘进论文的中英对照段落）"
exit $RC
