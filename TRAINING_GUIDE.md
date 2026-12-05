# 回转窑 GNN 训练手册（本地 RTX 2060 版）

> **计算类操作（训练/生成数据/rollout/画图/校验）全部自己在 PyCharm 跑**；

---

## 一、训练（含温度特征）

**脚本**：`train_kiln_full.py`（项目根目录）

- 默认：数据集 `data/datapkls_120`（120帧，快速验证）、batch=4、epochs=100、早停 patience=30
- 直接点运行即可，自动用 GPU（RTX 2060）
- 每隔 2 个 epoch 打印 `Epoch N: train_loss=... val_loss=...`
- 产出：
  - `checkpoint/kiln_best.pth` —— 最佳模型（val_loss 最低时）
  - `checkpoint/kiln_simulator.pth` —— 断点续训用

**关键点**：
- RTX 2060 只有 6.4GB 显存，batch 固定 4，别改大（>=8 会显存溢出）
- 120 帧单 epoch 约 9 分钟（慢）；要更快可减少 `--epochs`
- 训全量 517 帧：换 `--dataset data/datapkls`（但 RTX 2060 会很慢，正式训练放 ULHPC，见 `hpc/上机过程记录_20261025.md`）

```bash
# 快速训练（120帧，30 epoch）
python train_kiln_full.py --dataset data/datapkls_120 --epochs 30

# 断点续训
python train_kiln_full.py --resume
```

---

## 二、Rollout（训练完 → 自回归预测）

**脚本**：`rollout_kiln.py`

- 载入 `checkpoint/kiln_best.pth`，在 test 集上自回归推演（同时预测速度和温度）
- 默认推 50 步，输出 RMSE（速度 m/s + 温度 K）随步数曲线
- 产出 `result/kiln_rollout.pkl`（4 数组：速度预测/真值 + 温度预测/真值）

```bash
python rollout_kiln.py --ckpt checkpoint/kiln_best.pth --rollout_steps 50
```

---

## 三、画对比图（预测 vs 真值）

**脚本**：`tools/render_kiln.py`

- 默认画**温度场**对比（三栏：真值 | 预测 | 误差）
- 加 `--field velocity` 可改画速度场
- 产出 `videos/kiln_rollout_temperature.gif`（温度）+ `_velocity.gif`（速度）

```bash
python tools/render_kiln.py                 # 温度场对比（默认）
python tools/render_kiln.py --field velocity  # 速度场对比
```

**画速度矢量对比**（箭头方向=流向、长度=流速）：

```bash
python tools/render_vector_kiln.py           # 三栏：真值矢量 | 预测矢量 | 叠加(红=真值,蓝=预测)
python tools/render_vector_kiln.py --n_arrows 600  # 箭头太多/太少可调这个数
```
产出 `videos/kiln_rollout_vector.gif`

---

## 四、真实 CFD 温度场可视化

**脚本**：`starter_code/visualize_temperature.py`

- 直接从 EnSight 数据读温度，画真实流场演化动画
- `--step 10` = 2秒间隔抽帧（覆盖完整 0~103s 降温过程）
- 产出 `videos/temperature_cfd.gif`

```bash
python starter_code/visualize_temperature.py --step 10
```

---

## 五、常用校验 / 数据处理

- **全量校验网格一致性**：`python starter_code/06_validate_all_frames.py`（无需参数）
- **重新生成数据集**：`python starter_code/09_ensight_to_h5.py --frames 517 --out data/datapkls`

---

## 六、卡住了怎么办

常见坑已在脚本里处理：
- 显存溢出（batch 太大）→ batch 固定 4
- loss=NaN → 已通过 node_type 0/1 两类解决
- 图乱码/不更新 → 已通过 masked_triangulation + 每帧重画解决
