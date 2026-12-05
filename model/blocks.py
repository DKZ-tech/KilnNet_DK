# Adapted from echowve/meshGraphNets_pytorch (Apache License 2.0).
# Modified by Dongkuan Zhang for KilnNet. See NOTICE for details.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add
from utils.utils import decompose_graph
from torch_geometric.data import Data
import numpy as np

# =====================================================================
# 本文件 = 消息传递的"两小步"，是 MeshGraphNets 的心脏（讲解重点！）
#   第一步 EdgeBlock：每条边（纸条）根据两端节点更新内容
#   第二步 NodeBlock：每个节点把收到的所有纸条加总，更新自己状态
# =====================================================================


class EdgeBlock(nn.Module):
    """第一步：更新"纸条"（边消息）
    每条边连接两个节点：发送方(sender)和接收方(receiver)
    新纸条内容 = f(发送方状态, 接收方状态, 旧纸条内容)——三份信息拼在一起过一个小网络
    """

    def __init__(self, custom_func=None):

        super(EdgeBlock, self).__init__()
        self.net = custom_func   # 一个小网络(MLP)，负责"混合"三份信息


    def forward(self, graph):

        node_attr, edge_index, edge_attr, _ = decompose_graph(graph)
        senders_idx, receivers_idx = edge_index   # 边的两端：谁发给谁
        edges_to_collect = []

        senders_attr = node_attr[senders_idx]     # 取出每条边"发送方"节点的状态
        receivers_attr = node_attr[receivers_idx] # 取出每条边"接收方"节点的状态

        # 把三份信息按顺序拼成一条长向量：
        # [发送方状态 | 接收方状态 | 旧纸条内容]
        edges_to_collect.append(senders_attr)
        edges_to_collect.append(receivers_attr)
        edges_to_collect.append(edge_attr)

        collected_edges = torch.cat(edges_to_collect, dim=1)

        edge_attr_ = self.net(collected_edges)   # 过小网络，算出新纸条

        return Data(x=node_attr, edge_attr=edge_attr_, edge_index=edge_index)



    
class NodeBlock(nn.Module):
    """第二步：更新"节点"状态
    每个节点把发给自己的所有纸条加在一起（收件箱汇总），
    新状态 = f(自己的旧状态, 纸条汇总)
    """

    def __init__(self, custom_func=None):

        super(NodeBlock, self).__init__()

        self.net = custom_func

    def forward(self, graph):
        # Decompose graph
        edge_attr = graph.edge_attr
        nodes_to_collect = []

        _, receivers_idx = graph.edge_index
        num_nodes = graph.num_nodes
        # scatter_add = "收件箱汇总"：按接收方分组，把发给同一个节点的所有纸条逐项相加
        # 例：节点3收到5条纸条，就把这5条纸条的向量直接加成1条汇总向量
        agg_received_edges = scatter_add(edge_attr, receivers_idx, dim=0, dim_size=num_nodes)

        # 拼接：[自己的旧状态 | 收到的纸条汇总]
        nodes_to_collect.append(graph.x)
        nodes_to_collect.append(agg_received_edges)
        collected_nodes = torch.cat(nodes_to_collect, dim=-1)
        x = self.net(collected_nodes)   # 过小网络，得到节点新状态
        return Data(x=x, edge_attr=edge_attr, edge_index=graph.edge_index)
       
            
            
        