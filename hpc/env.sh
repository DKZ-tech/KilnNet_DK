#!/bin/bash
# ============================================================================
# hpc/env.sh —— 公共环境加载（被所有 sbatch 脚本 source）
# ----------------------------------------------------------------------------
# 环境方案：micromamba 提供 Python 3.10（链接系统 glibc），pip 装 torch + PyG。
#   ⚠ 不能用 EESSI 的 Python——EESSI 自带 glibc 与系统 NVIDIA driver 冲突，
#   导致 torch.cuda.is_available()=False。V100 无 EESSI GPU 注入，必须绕开。
# GPU 跑在 Iris 集群 gpu 分区（V100，gres=gpu:volta:1）。
# ============================================================================

# ---- 1. micromamba 环境（不用 EESSI）----
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
export PATH="$HOME/bin:$PATH"
if [ -x "$HOME/bin/micromamba" ]; then
    eval "$("$HOME/bin/micromamba" shell hook -s bash)"
    micromamba activate kiln
else
    echo "⚠ 未找到 micromamba，请先运行：bash hpc/setup_env.sh"
fi

# ---- 2. 项目路径（改成你的实际路径）----
export PROJECT_DIR="${PROJECT_DIR:-$HOME/kilnnet}"
cd "$PROJECT_DIR" || { echo "❌ 项目目录不存在: $PROJECT_DIR"; exit 1; }

export PYTHON="${PYTHON:-python}"

# ---- 3. 运行参数（各 sbatch 脚本可覆盖）----
export DATASET="${DATASET:-$PROJECT_DIR/data/datapkls}"     # 全量 517 帧
export OUT_DIR="${OUT_DIR:-$PROJECT_DIR/result/ablation}"
export EPOCHS="${EPOCHS:-600}"
export BATCH="${BATCH:-8}"                                   # V100 16GB 卡；batch 8 实测不 OOM
export SEEDS="${SEEDS:-42,43,44}"
export ROLLOUT_STEPS="${ROLLOUT_STEPS:-100}"
export EVAL_SPLITS="${EVAL_SPLITS:-valid,test}"

# ---- 4. 可复现 & 少占显存碎片 ----
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$PROJECT_DIR/logs" "$PROJECT_DIR/hpc/logs" "$OUT_DIR"

echo "-----------------------------------------------------------------------"
echo "PROJECT_DIR = $PROJECT_DIR"
echo "PYTHON      = $($PYTHON --version 2>&1)  ($(command -v $PYTHON))"
echo "DATASET     = $DATASET"
echo "OUT_DIR     = $OUT_DIR"
echo "EPOCHS/BATCH= $EPOCHS / $BATCH     SEEDS=$SEEDS"
echo "SLURM_JOB   = ${SLURM_JOB_ID:-<无>}   节点=$(hostname)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
fi
echo "-----------------------------------------------------------------------"
