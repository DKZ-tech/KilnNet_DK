# 回转窑 GNN 项目 —— HPC（SLURM）脚本目录

> **权威上机文档是 [`上机过程记录_20261025.md`](上机过程记录_20261025.md)**（含 micromamba 方案、7 个坑、从零到提交的完整命令）。
> 本文件只做「脚本清单 + 关键事实」速查，详细步骤请看上机过程记录。
>
> 旧 [`从零跑上ULHPC完整手册.md`](从零跑上ULHPC完整手册.md) 的 **EESSI 方案已废弃**，勿再参考。

---

## 0. 关键事实（实测定论，别再踩）

| 项 | 事实 |
|---|---|
| 集群 | GPU 在 **Iris**（Aion 纯 CPU 无 GPU） |
| GPU 型号 | V100 SXM2 **16GB**（`gpu` 分区混 16GB，非 32GB） |
| gres 写法 | `--gres=gpu:volta:1`（**不是** `gpu:v100:1`） |
| 环境方案 | **micromamba**（Python 3.10 链接系统 glibc；EESSI 的 glibc 与 NVIDIA 驱动冲突，CUDA 不可用） |
| torch/PyG | torch 2.1.2+cu121 / PyG 2.4.0 / numpy 1.26.4 |
| batch | **8**（16 会在 16GB 卡上 OOM） |
| 代码上传 | **scp**（GitHub 仓库私有，匿名 clone 404） |
| 数据 | 43MB（517 帧 / 5066 节点 / 22616 边） |

---

## 1. 目录内容

| 文件 | 作用 |
|---|---|
| `env.sh` | 公共环境变量（micromamba 激活 + 路径 + batch 等） |
| `setup_env.sh` | 一次性装环境（micromamba + torch + PyG，GPU 节点跑） |
| `check_data.sh` | 上传后自检：H5 规格 + 模块导入 + 测试套件 |
| `train.sbatch` | 单次完整训练（论文主模型） |
| `ablation.sbatch` | 消融矩阵，SLURM **数组任务**（7 档 × 3 seed = 21 任务） |
| `rollout_render.sbatch` | 自回归 rollout（GIF 渲染需另跑 `tools/render_kiln.py`） |
| `benchmark.sbatch` | 加速比基准 |
| `logs/` | 作业日志 |

---

## 2. 一页速查（HPC 已闭环，此为复现用）

```bash
# 环境（一次性）
bash hpc/setup_env.sh && bash hpc/check_data.sh

# 单次训练 / 消融矩阵 / 出图 / 加速比
sbatch hpc/train.sbatch
sbatch hpc/ablation.sbatch                 # 21 任务
sbatch hpc/rollout_render.sbatch           # rollout（GIF 需再跑 tools/render_kiln.py）
CKPT=$PWD/result/ablation/A5_s42/best.pth FLUENT_SEC_PER_STEP=217.6 sbatch hpc/benchmark.sbatch

# 汇总 / 出图 / 渲染 GIF
python run_ablation.py --summary_only --dataset data/datapkls --out_dir result/ablation
python tools/plot_ablation.py --out_dir result/ablation --split test
python tools/render_kiln.py --field temperature   # + velocity

# 监控 / 取消
squeue -u $USER -r
scancel <jobid>
tail -f hpc/logs/*.out
```

---

## 3. 坑清单（详见上机过程记录，这里只列名）

1. EESSI glibc 与 NVIDIA 驱动冲突 → CUDA 永远 False → 改 micromamba
2. `graph.keys` 少括号（PyG 1.x→2.x API）
3. gres 写法 `gpu:v100:1` → `gpu:volta:1`
4. Windows 上传脚本 CRLF 换行符
5. GitHub 私有仓库无法匿名 clone → scp
6. sbatch 脚本用 `BASH_SOURCE` 定位 env.sh 失效 → 绝对路径
7. V100 是 16GB 卡，batch=16 OOM → batch=8
8. `run_ablation.py` 吞掉失败（exit 0），sacct 显示 COMPLETED 但实际 OOM → 必须查 .out 日志
