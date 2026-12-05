#!/bin/bash
# ============================================================================
# hpc/setup_env.sh —— 在 GPU 计算节点上准备 Python 环境
# ----------------------------------------------------------------------------
# 用法：在 Iris GPU 节点上运行（srun 交互式或 sbatch 作业里）：
#   bash hpc/setup_env.sh
#
# 方案：micromamba 提供 Python 3.10（链接系统 glibc），pip 装 torch 2.1.2+PyG。
#   关键：不能用 EESSI 的 Python——EESSI 自带 glibc，与系统 NVIDIA driver 的
#   glibc(2.28) 冲突，导致 torch.cuda.is_available()=False（"no NVIDIA driver"）。
#   V100 已无 EESSI GPU 注入（host_injections 为空），必须绕开 EESSI。
# ============================================================================
set -e

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR"

echo "==========================================================="
echo "准备环境: micromamba Python 3.10 + torch 2.1.2(cu121) + PyG"
echo "项目目录: $PROJECT_DIR"
echo "==========================================================="

# ---- 1. 安装 micromamba（轻量 conda，单一二进制）----
if [ ! -x "$HOME/bin/micromamba" ]; then
    echo "下载 micromamba ..."
    mkdir -p "$HOME/bin"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$HOME" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
export PATH="$HOME/bin:$PATH"

# ---- 2. 建 Python 3.10 环境 ----
if ! micromamba env list 2>/dev/null | grep -q "kiln"; then
    echo "创建 kiln 环境（Python 3.10）..."
    micromamba create -n kiln -c conda-forge python=3.10 pip -y
fi

# ---- 3. pip 装 torch + PyG ----
echo "pip 安装 torch 2.1.2 + PyG ..."
micromamba run -n kiln pip install --upgrade pip
micromamba run -n kiln pip install torch==2.1.2
micromamba run -n kiln pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.2+cu121.html
micromamba run -n kiln pip install torch-geometric==2.4.0
micromamba run -n kiln pip install "numpy<2.0" h5py matplotlib scipy opencv-python-headless pillow tqdm

# ---- 4. 自检 ----
echo ""
echo "---- 自检 ----"
micromamba run -n kiln python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
micromamba run -n kiln python -c "import torch_geometric, h5py, numpy; print('pyg', torch_geometric.__version__, '| numpy', numpy.__version__, '| h5py OK')"

echo ""
echo "✅ 环境就绪。下一步："
echo "   bash hpc/check_data.sh   # 检查数据与代码"
echo "   sbatch hpc/train.sbatch  # 单次训练"
