# Adapted from echowve/meshGraphNets_pytorch (Apache License 2.0).
# Modified by Dongkuan Zhang for KilnNet. See NOTICE for details.
from .model import EncoderProcesserDecoder
import torch.nn as nn
import torch
from torch_geometric.data import Data
from utils import normalization
import os

# =====================================================================
# 本文件 = 模型的"总管家"：管数据怎么进、结果怎么出
#   - 拼节点特征（速度2 + 温度1 + 类型one-hot9 → 12维）
#   - 训练时：给输入加小噪声、算出"真值变化量"给模型对答案
#   - 推理时：把模型输出还原成真实的下一帧速度与温度
# =====================================================================


class Simulator(nn.Module):

    def __init__(self, message_passing_num, node_input_size, edge_input_size, device, model_dir='checkpoint/simulator.pth') -> None:
        super(Simulator, self).__init__()

        self.node_input_size =  node_input_size
        self.edge_input_size = edge_input_size
        self.model_dir = model_dir
        self.device = device
        # 真正的 MeshGraphNets 网络：编码器 + 15层处理器 + 解码器
        self.model = EncoderProcesserDecoder(message_passing_num=message_passing_num, node_input_size=node_input_size, edge_input_size=edge_input_size).to(device)
        # 输出 3 维：速度增量(2) + 温度变化率(1)
        self._output_normalizer = normalization.Normalizer(size=3, name='output_normalizer', device=device)
        self._node_normalizer = normalization.Normalizer(size=node_input_size, name='node_normalizer', device=device)

        print('Simulator model initialized')

    def update_node_attr(self, frames, temperature, types:torch.Tensor):
        """拼装节点特征：速度(2) + 温度(1) + 类型one-hot(9) = node_input_size 维"""
        node_feature = []

        node_feature.append(frames)  # 当前速度 (N,2)
        node_feature.append(temperature)  # 当前温度 (N,1)
        node_type = torch.squeeze(types.long())
        one_hot = torch.nn.functional.one_hot(node_type, 9)
        node_feature.append(one_hot)  # 类型 one-hot (N,9)

        node_feats = torch.cat(node_feature, dim=1)  # (N, 2+1+9=12)
        attr = self._node_normalizer(node_feats, self.training)

        return attr

    def velocity_to_accelation(self, noised_frames, next_velocity):
        """用差分造速度"真值标签"：真值变化量 = 下一帧速度 - 当前(带噪声)速度"""
        acc_next = next_velocity - noised_frames
        return acc_next

    def temperature_to_change(self, temperature, next_temperature):
        """温度变化率真值 = 下一帧温度 - 当前温度"""
        return next_temperature - temperature

    def forward(self, graph:Data, velocity_sequence_noise):
        """两个分支：
        训练时 -> 加噪声，返回（预测[速度增量2+温度变化1], 真值[同]）
        推理时 -> 不加噪声，返回（下一帧速度, 下一帧温度）"""

        if self.training:

            node_type = graph.x[:, 0:1]     # 第0列：节点类型
            frames = graph.x[:, 1:3]        # 第1~2列：当前速度
            temperature = graph.x[:, 3:4]   # 第3列：当前温度
            target = graph.y                # 真值：下一帧 [速度2 | 温度1] = 3维

            target_v = target[:, 0:2]       # 下一帧速度真值
            target_T = target[:, 2:3]       # 下一帧温度真值

            noised_frames = frames + velocity_sequence_noise
            node_attr = self.update_node_attr(noised_frames, temperature, node_type)
            graph.x = node_attr
            predicted = self.model(graph)   # 预测的变化量 [速度增量2 | 温度变化1] = 3维

            # 真值变化量（速度增量 + 温度变化）
            target_acc = self.velocity_to_accelation(noised_frames, target_v)  # (N,2)
            target_dT = self.temperature_to_change(temperature, target_T)      # (N,1)
            target_change = torch.cat([target_acc, target_dT], dim=1)          # (N,3)
            target_change_normalized = self._output_normalizer(target_change, self.training)

            return predicted, target_change_normalized

        else:
            # 推理分支：不加噪声
            node_type = graph.x[:, 0:1]
            frames = graph.x[:, 1:3]
            temperature = graph.x[:, 3:4]
            node_attr = self.update_node_attr(frames, temperature, node_type)
            graph.x = node_attr
            predicted = self.model(graph)   # 归一化的变化量 [速度增量2 | 温度变化1]

            change = self._output_normalizer.inverse(predicted)  # 反归一化
            velocity_update = change[:, 0:2]
            temperature_update = change[:, 2:3]

            predicted_velocity = frames + velocity_update
            predicted_temperature = temperature + temperature_update

            return predicted_velocity, predicted_temperature

    def load_checkpoint(self, ckpdir=None):
        
        if ckpdir is None:
            ckpdir = self.model_dir
        dicts = torch.load(ckpdir, map_location=self.device)
        self.load_state_dict(dicts['model'])

        keys = list(dicts.keys())
        keys.remove('model')

        for k in keys:
            v = dicts[k]
            # 跳过非模型属性（如 optimizer/epoch/best_val_loss 等训练元信息）
            if not hasattr(self, k):
                continue
            for para, value in v.items():
                object = eval('self.'+k)
                setattr(object, para, value)

        print("Simulator model loaded checkpoint %s"%ckpdir)

    def save_checkpoint(self, savedir=None):
        if savedir is None:
            savedir=self.model_dir

        os.makedirs(os.path.dirname(self.model_dir), exist_ok=True)
        
        model = self.state_dict()
        _output_normalizer = self._output_normalizer.get_variable()
        _node_normalizer  = self._node_normalizer.get_variable()
        # _edge_normalizer = self._edge_normalizer.get_variable()

        to_save = {'model':model, '_output_normalizer':_output_normalizer, '_node_normalizer':_node_normalizer}

        torch.save(to_save, savedir)
        print('Simulator model saved at %s'%savedir)