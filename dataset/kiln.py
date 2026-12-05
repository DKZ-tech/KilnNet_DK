#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
kiln.py —— 回转窑 plane-zx 截面 GNN 数据集类
==============================================
针对回转窑数据做适配（对比 dataset/fpc.py 的圆柱绕流）：

数据结构差异：
  - 回转窑是【单条轨迹】：一个 H5 文件里直接是字段
      pos(N,2) / node_type(N,) / edge_index(2,E) / velocity(T,N,2) / pressure(T,N)
  - 圆柱绕流 fpc.py 是【多条轨迹】：H5 一级 keys 是轨迹名，每条轨迹下才有字段

图结构差异：
  - 回转窑用【真实单元邻接】，H5 里直接存 edge_index（多边形单元，不能用 FaceToEdge）
  - 速度 2 维(x,z)，压力 1 维，node_type 阶段一全 0（one-hot 后 9 位，兼容 node_input_size=11）
  - 时间步长 0.2s（非 0.01）

输出 graph.x 结构（对齐 simulator.py）：
  [node_type(1) | velocity_cur(2) | temperature_cur(1) | pressure_cur(1) | time(1)] = 6 维
  simulator 实际取 x[:,0:1](类型)、x[:,1:3](速度)、x[:,3:4](温度)，其余为兼容占位。

另外提供：
  graph.y         下一帧绝对状态 [v_next(2) | T_next(1)]
  graph.prev_delta 上一帧真值增量 Δu_{t-1}（3 维，物理单位）
                  → 供二阶时间积分 Adams-Bashforth 使用，见 utils/integrator.py
"""

from torch.utils.data import IterableDataset
import os
import numpy as np
import os.path as osp
import h5py
from torch_geometric.data import Data
import torch


class Kiln(IterableDataset):
    """回转窑单轨迹数据集。迭代时随机选一帧，返回「当前帧→下一帧」的图样本。

    rollout_k : int
        多步展开训练时，除 graph.y（第 1 步真值）外再附带
        graph.future (rollout_k, N, 3)，即 t+1 … t+k 的真值序列。
        默认 1 时不附带，行为与历史版本完全一致。
    """

    def __init__(self, max_epochs, dataset_dir, split='train', rollout_k=1):
        super().__init__()
        dataset_dir = osp.join(dataset_dir, split + '.h5')
        assert os.path.isfile(dataset_dir), '%s not exist' % dataset_dir

        self.max_epochs = max_epochs
        self.time_iterval = 0.2  # 瞬态时间步长 0.2s
        self.rollout_k = max(1, int(rollout_k))

        # 一次性读入整条轨迹（单轨迹，数据量小，直接全内存）
        with h5py.File(dataset_dir, 'r') as f:
            self.pos = f['pos'][:]                    # (N,2)
            self.node_type = f['node_type'][:]        # (N,)
            self.edge_index = f['edge_index'][:]      # (2,E)
            self.velocity = f['velocity'][:]          # (T,N,2)
            self.pressure = f['pressure'][:]          # (T,N)
            self.temperature = f['temperature'][:]    # (T,N)

        self.T = self.velocity.shape[0]
        assert self.T >= 2, '至少需要 2 帧才能差分'
        assert self.T - 1 - self.rollout_k >= 0, (
            f'rollout_k={self.rollout_k} 超过可用帧数 T={self.T}')
        print(f'Dataset {dataset_dir} Initialized: {self.T} 帧, '
              f'{self.pos.shape[0]} 节点, {self.edge_index.shape[1]} 条边'
              + (f'，多步展开 k={self.rollout_k}' if self.rollout_k > 1 else ''))

    def __iter__(self):
        return self._iterator()

    def _iterator(self):
        # 多步展开训练时，起始帧 si 必须留出 k 帧余量；
        # 只截断可用起点集合（不做任何边界外插/重复填充），确保每条展开序列
        # 全部由真实真值帧构成——这是与评估口径一致的硬要求。
        max_start = self.T - 1 - self.rollout_k
        epoch = 0
        while epoch < self.max_epochs:
            perm = np.random.permutation(max_start + 1)
            for si in perm:
                yield self._make_graph(si)
            epoch += 1
            print(f'Epcho {epoch} Finished')

    def _make_graph(self, selected_frame):
        # graph.x 结构： [node_type(1) | velocity(2) | temperature(1) | pressure(1) | time(1)] = 6 维
        node_type = self.node_type.reshape(-1, 1).astype(np.float32)
        cur_v = self.velocity[selected_frame]                    # (N,2)
        cur_T = self.temperature[selected_frame].reshape(-1, 1)  # (N,1)
        cur_p = self.pressure[selected_frame].reshape(-1, 1)     # (N,1)
        time_vec = np.full((self.pos.shape[0], 1),
                           self.time_iterval * selected_frame, dtype=np.float32)

        node_attr = np.hstack((node_type, cur_v, cur_T, cur_p, time_vec))  # (N,6)

        # graph.y: 下一帧 [velocity(2) | temperature(1)] = 3 维真值
        next_v = self.velocity[selected_frame + 1]                    # (N,2)
        next_T = self.temperature[selected_frame + 1].reshape(-1, 1)  # (N,1)
        target = np.hstack((next_v, next_T))                          # (N,3)

        # graph.prev_delta: 上一步的真值增量 Δu_{t-1} = u_t − u_{t-1}，3 维
        # 供二阶时间积分（Adams-Bashforth 2）使用 —— 见 utils/integrator.py。
        # t=0 没有历史帧：直接取 Δu_t 本身，使 AB2 组合退化为欧拉
        # （(2/3)Δ+(1/3)Δ=Δ），避免给网络喂入伪标签。
        if selected_frame > 0:
            prev_v = self.velocity[selected_frame - 1]
            prev_T = self.temperature[selected_frame - 1].reshape(-1, 1)
            prev_state = np.hstack((prev_v, prev_T))
        else:
            prev_state = np.hstack((cur_v, cur_T))
        prev_delta = (np.hstack((cur_v, cur_T)) - prev_state).astype(np.float32)

        g = Data(
            x=torch.as_tensor(node_attr, dtype=torch.float32),
            edge_index=torch.as_tensor(self.edge_index, dtype=torch.long),
            y=torch.as_tensor(target, dtype=torch.float32),
            prev_delta=torch.as_tensor(prev_delta, dtype=torch.float32),
            pos=torch.as_tensor(self.pos, dtype=torch.float32),
        )
        if self.rollout_k > 1:
            # 多步展开训练的真值序列：t+1 … t+k，形状 (k, N, 3)
            fut = np.empty((self.rollout_k, self.pos.shape[0], 3), dtype=np.float32)
            for j in range(self.rollout_k):
                fr = selected_frame + 1 + j
                fut[j, :, 0:2] = self.velocity[fr]
                fut[j, :, 2] = self.temperature[fr]
            g.future = torch.as_tensor(fut, dtype=torch.float32)
        return g


class KilnRollout(IterableDataset):
    """回转窑自回归 rollout 数据集（顺序逐帧，不随机）。"""

    def __init__(self, dataset_dir, split='test'):
        dataset_dir = osp.join(dataset_dir, split + '.h5')
        assert os.path.isfile(dataset_dir), '%s not exist' % dataset_dir
        self.time_iterval = 0.2

        with h5py.File(dataset_dir, 'r') as f:
            self.pos = f['pos'][:]
            self.node_type = f['node_type'][:]
            self.edge_index = f['edge_index'][:]
            self.velocity = f['velocity'][:]
            self.pressure = f['pressure'][:]
            self.temperature = f['temperature'][:]

        self.T = self.velocity.shape[0]
        self.cur_index = 0

    def __iter__(self):
        self.cur_index = 0
        return self

    def __next__(self):
        if self.cur_index >= self.T - 1:
            raise StopIteration
        si = self.cur_index

        node_type = self.node_type.reshape(-1, 1).astype(np.float32)
        cur_v = self.velocity[si]
        cur_T = self.temperature[si].reshape(-1, 1)
        cur_p = self.pressure[si].reshape(-1, 1)
        time_vec = np.full((self.pos.shape[0], 1), self.time_iterval * si, dtype=np.float32)

        node_attr = np.hstack((node_type, cur_v, cur_T, cur_p, time_vec))  # (N,6)
        next_v = self.velocity[si + 1]
        next_T = self.temperature[si + 1].reshape(-1, 1)
        target = np.hstack((next_v, next_T))  # (N,3)

        # 上一步真值增量（二阶积分用；si=0 无历史 → 取 0，AB2 首步自动退化为欧拉）
        if si > 0:
            prev_state = np.hstack((self.velocity[si - 1],
                                    self.temperature[si - 1].reshape(-1, 1)))
        else:
            prev_state = np.hstack((cur_v, cur_T))
        prev_delta = (np.hstack((cur_v, cur_T)) - prev_state).astype(np.float32)

        g = Data(
            x=torch.as_tensor(node_attr, dtype=torch.float32),
            edge_index=torch.as_tensor(self.edge_index, dtype=torch.long),
            y=torch.as_tensor(target, dtype=torch.float32),
            prev_delta=torch.as_tensor(prev_delta, dtype=torch.float32),
            pos=torch.as_tensor(self.pos, dtype=torch.float32),
        )
        self.cur_index += 1
        return g
