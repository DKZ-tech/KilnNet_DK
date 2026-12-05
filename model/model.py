# Adapted from echowve/meshGraphNets_pytorch (Apache License 2.0).
# Modified by Dongkuan Zhang for KilnNet. See NOTICE for details.
import torch.nn as nn
from .blocks import EdgeBlock, NodeBlock
from utils.utils import decompose_graph, copy_geometric_data
from torch_geometric.data import Data

# =====================================================================
# 本文件 = MeshGraphNets 的整体骨架：编码器 → 处理器 → 解码器
# 讲解时先看本文件建立全局观，再进 blocks.py 看消息传递的细节
# =====================================================================

def build_mlp(in_size, hidden_size, out_size, lay_norm=True):
    # MLP = 一个多层小网络（3层全连接+ReLU），是全模型最小的"积木"
    # 不管是编码器、处理器还是解码器，内部干活的全是这个积木
    # 作用：把一组数字"翻译"成另一组数字（可以理解为一次复杂的查表+加权）
    module = nn.Sequential(nn.Linear(in_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, out_size))
    if lay_norm: return nn.Sequential(module,  nn.LayerNorm(normalized_shape=out_size))  # LayerNorm：把输出拉回统一量级，训练更稳
    return module


class Encoder(nn.Module):
    """编码器：把物理量翻译成统一的"暗号"
    输入：节点原始特征（类型one-hot 9维 + 速度 2维 = 11维）、边原始特征（3维）
    输出：统一翻译成 128 维的内部表示（hidden_size）
    """

    def __init__(self,
                edge_input_size=128,
                node_input_size=128,
                hidden_size=128):
        super(Encoder, self).__init__()

        self.eb_encoder = build_mlp(edge_input_size, hidden_size, hidden_size)   # 边的翻译器
        self.nb_encoder = build_mlp(node_input_size, hidden_size, hidden_size)   # 节点的翻译器

    def forward(self, graph):

        node_attr, _, edge_attr, _ = decompose_graph(graph)
        node_ = self.nb_encoder(node_attr)   # 节点特征 -> 128维暗号
        edge_ = self.eb_encoder(edge_attr)   # 边特征   -> 128维暗号

        return Data(x=node_, edge_attr=edge_, edge_index=graph.edge_index)



class GnBlock(nn.Module):
    """处理器里的一层 = 一轮"传纸条"
    内部先更新边消息（EdgeBlock），再更新节点状态（NodeBlock）
    """

    def __init__(self, hidden_size=128):

        super(GnBlock, self).__init__()


        eb_input_dim = 3 * hidden_size   # 边更新要看的输入：发送方+接收方+旧边消息，三份128维拼一起
        nb_input_dim = 2 * hidden_size   # 节点更新要看的输入：自己旧状态+收到的消息汇总
        nb_custom_func = build_mlp(nb_input_dim, hidden_size, hidden_size)
        eb_custom_func = build_mlp(eb_input_dim, hidden_size, hidden_size)

        self.eb_module = EdgeBlock(custom_func=eb_custom_func)
        self.nb_module = NodeBlock(custom_func=nb_custom_func)

    def forward(self, graph):

        graph_last = copy_geometric_data(graph)   # 先把上一轮的状态存一份（残差连接要用）
        graph = self.eb_module(graph)             # 第一步：每条边（纸条）根据两端节点更新内容
        graph = self.nb_module(graph)             # 第二步：每个节点把收到的纸条加总，更新自己
        # 残差连接：新状态 = 旧状态 + 本轮更新量
        # 好比"在原文上批注修改"，而不是每次重写全文——深层网络更容易训练
        edge_attr = graph_last.edge_attr + graph.edge_attr
        x = graph_last.x + graph.x
        return Data(x=x, edge_attr=edge_attr, edge_index=graph.edge_index)



class Decoder(nn.Module):
    """解码器：把 128 维暗号翻译回物理量
    只对节点操作（纸条用完了），输出每个节点的"速度变化量"（2维：x、y 两个方向）
    """

    def __init__(self, hidden_size=128, output_size=2):
        super(Decoder, self).__init__()
        self.decode_module = build_mlp(hidden_size, hidden_size, output_size, lay_norm=False)

    def forward(self, graph):
        return self.decode_module(graph.x)


class EncoderProcesserDecoder(nn.Module):
    """MeshGraphNets 完整模型 = 编码器 + N层处理器 + 解码器
    数据流向：物理量 --编码--> 暗号 --15轮传纸条--> 暗号 --解码--> 速度变化量
    """

    def __init__(self, message_passing_num, node_input_size, edge_input_size, hidden_size=128):

        super(EncoderProcesserDecoder, self).__init__()

        self.encoder = Encoder(edge_input_size=edge_input_size, node_input_size=node_input_size, hidden_size=hidden_size)

        # 处理器：堆叠 message_passing_num 层"传纸条"（本项目=15层）
        # 层数越多，信息传得越远：15层 ≈ 每个节点能看到周围15跳邻居的状态
        processer_list = []
        for _ in range(message_passing_num):
            processer_list.append(GnBlock(hidden_size=hidden_size))
        self.processer_list = nn.ModuleList(processer_list)

        # 解码器输出尺寸=3：速度变化量(2) + 温度变化率(1)
        self.decoder = Decoder(hidden_size=hidden_size, output_size=3)

    def forward(self, graph):

        graph= self.encoder(graph)          # 1. 编码：物理量 -> 暗号
        for model in self.processer_list:
            graph = model(graph)            # 2. 处理：连传15轮纸条
        decoded = self.decoder(graph)       # 3. 解码：暗号 -> 速度变化量

        return decoded







