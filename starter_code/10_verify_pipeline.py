#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证回转窑数据集 + 模型前向是否跑通（用项目 .venv 运行）。"""

import sys
sys.path.insert(0, 'D:/Github_projects/meshGraphNets_pytorch')

import torch
from torch_geometric.loader import DataLoader
import torch_geometric.transforms as T
from dataset.kiln import Kiln
from model.simulator import Simulator
from utils.noise import get_velocity_noise
from utils.utils import NodeType

print('=== 1. 构建数据集 ===')
ds = Kiln(dataset_dir='data/datapkls_small', split='train', max_epochs=1)
loader = DataLoader(dataset=ds, batch_size=4, num_workers=0)

print('\n=== 2. 取第一个 batch ===')
# 用 Cartesian + Distance 生成 edge_attr（相对坐标2维 + 距离1维 = 3维）
transformer = T.Compose([T.Cartesian(norm=False), T.Distance(norm=False)])

batch = None
for i, graph in enumerate(loader):
    batch = graph
    break

print('graph keys:', graph.keys)
print('x shape:', graph.x.shape)
print('edge_index shape:', graph.edge_index.shape)
print('y shape:', graph.y.shape)

# 应用变换生成 edge_attr
graph = transformer(graph)
print('edge_attr shape:', graph.edge_attr.shape)
print('edge_attr[0]:', graph.edge_attr[0])

print('\n=== 3. 模型前向 ===')
device = torch.device('cpu')
sim = Simulator(message_passing_num=15, node_input_size=11, edge_input_size=3, device=device)
graph = graph.to(device)
noise = get_velocity_noise(graph, noise_std=2e-2, device=device)
pred_acc, target_acc = sim(graph, noise)
print('predicted acc shape:', pred_acc.shape)
print('target acc shape:', target_acc.shape)

# 掩码 + loss
node_type = graph.x[:, 0]
mask = torch.logical_or(node_type == NodeType.NORMAL, node_type == NodeType.OUTFLOW)
errors = ((pred_acc - target_acc) ** 2)[mask]
loss = torch.mean(errors)
print('loss:', loss.item())

print('\n✅ 数据 → 模型 → 损失 全链路跑通！')
