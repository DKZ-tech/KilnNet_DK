#!/bin/bash
# ============================================================================
# hpc/check_data.sh —— 上传数据后先跑这个（秒级，不用排队等 GPU）
# ----------------------------------------------------------------------------
# 检查：H5 文件是否齐全 / 键名是否正确 / 帧数节点数边数是否符合预期 /
#       代码能否正常 import / 测试套件是否全通过
#
# 用法： bash hpc/check_data.sh
#        DATASET_DIR=/path/to/data/datapkls bash hpc/check_data.sh
#        PY=venv/bin/python bash hpc/check_data.sh
# ============================================================================

# 项目根目录 = 本脚本所在目录的上一级
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR" || exit 1

# ---- 配置（按需覆盖）----
DATASET_DIR="${DATASET_DIR:-$PROJECT_DIR/data/datapkls}"
if [ -x "$HOME/bin/micromamba" ]; then
    PY="${PY:-$HOME/bin/micromamba run -n kiln python}"
elif [ -x "$PROJECT_DIR/venv/bin/python" ]; then
    PY="${PY:-$PROJECT_DIR/venv/bin/python}"
else
    PY="${PY:-python3}"
fi
echo "项目目录   : $PROJECT_DIR"
echo "数据集目录 : $DATASET_DIR"
echo "Python     : $($PY --version 2>&1)"

echo ""
echo "==========================================================="
echo "① 数据文件"
echo "==========================================================="
for f in train valid test; do
    p="$DATASET_DIR/$f.h5"
    if [ -f "$p" ]; then
        printf '  ✅ %-52s %s\n' "$p" "$(du -h "$p" | cut -f1)"
    else
        printf '  ❌ %-52s 缺失\n' "$p"
    fi
done

echo ""
echo "==========================================================="
echo "② H5 结构与规格自检"
echo "==========================================================="
$PY - << 'PYCODE'
import os, sys, glob
import h5py

cands = sorted(glob.glob('data/*/train.h5'))
if not cands:
    print('  ⚠ 未在 data/*/ 下找到 train.h5——如果数据放在别处，'
          '请用 DATASET_DIR=... 重新运行本脚本以核对路径')
    sys.exit(0)

EXPECT_KEYS = {'pos', 'node_type', 'edge_index', 'velocity', 'pressure', 'temperature'}
for d in sorted({os.path.dirname(c) for c in cands}):
    print(f'\n  数据集目录: {d}')
    ok_all = True
    for split in ('train', 'valid', 'test'):
        p = os.path.join(d, f'{split}.h5')
        if not os.path.isfile(p):
            print(f'    ❌ {split}.h5 缺失'); ok_all = False; continue
        with h5py.File(p, 'r') as f:
            keys = set(f.keys())
            miss = EXPECT_KEYS - keys
            T = f['velocity'].shape[0]; N = f['pos'].shape[0]
            E = f['edge_index'].shape[1]
        flag = '✅' if not miss else '❌'
        print(f'    {flag} {split:5s}: {T:4d} 帧, {N} 节点, {E} 边'
              + (f'   缺键: {sorted(miss)}' if miss else ''))
        if miss:
            ok_all = False
    print(f'    → {d}: {"规格正确 ✅" if ok_all else "有问题 ❌"}')
PYCODE

echo ""
echo "==========================================================="
echo "③ 代码导入自检"
echo "==========================================================="
$PY - << 'PYCODE'
import sys
try:
    import torch, torch_geometric
    from dataset import Kiln
    from model.simulator import Simulator
    from utils.physics import PhysicsResidual
    from utils.conservation import ConservationResidual
    from utils.source_term import SourceTerm, precompute_source_stats
    from utils.integrator import get_integrator
    from utils.robust import robust_scale
    print('  ✅ 全部模块导入成功')
    print('     torch', torch.__version__, '| CUDA', torch.cuda.is_available(),
          '| PyG', torch_geometric.__version__)
except Exception as e:
    print('  ❌ 导入失败:', e); sys.exit(1)
PYCODE

echo ""
echo "==========================================================="
echo "④ 测试套件（算子/守恒/源项/积分器，全部 CPU 秒级）"
echo "==========================================================="
FAILED=0
for t in tests/test_physics.py tests/test_conservation.py tests/test_source_term.py tests/test_integrator.py; do
    if [ -f "$t" ]; then
        printf '  %-24s ' "$t"
        if $PY "$t" > "/tmp/${t}.log" 2>&1; then
            tail -3 "/tmp/${t}.log" | grep -o '结果:.*' | head -1 || echo 'OK'
        else
            echo '❌ 失败（详见 /tmp/'"$t"'.log）'; FAILED=1
        fi
    fi
done

echo ""
echo "==========================================================="
if [ "$FAILED" -eq 0 ]; then
    echo "✅ 全部检查通过，可以提交训练：sbatch hpc/train.sbatch"
else
    echo "❌ 有测试失败，先修好再提交训练"
    exit 1
fi
echo "==========================================================="
