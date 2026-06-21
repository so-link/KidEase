import torch
from torch import nn
from torch.nn import functional as F
from .resnet import Resnet_Rnn_Backbone
from .vocal_model import Spectrogram_Backbone_new
from .fusion_model import CrossAttnFusionModal

class RoutingNetwork(nn.Module):
    def __init__(self, input_dim, num_experts):
        super().__init__()
        # 基础路由网络input_dim//2
        self.route_layer = nn.Sequential(
            # nn.Linear(input_dim, input_dim//2),
            # nn.BatchNorm1d(input_dim//2),
            # nn.ReLU(),
            nn.Linear(input_dim, num_experts)
        )

    def forward(self, x):
        # x: 输入特征 [batch_size, input_dim]
        
        # 计算基础路由权重
        base_weights = self.route_layer(x)  # [batch_size, num_experts]
        
        # 计算专家分配概率
        expert_weights = F.softmax(base_weights, dim=1)  # [batch_size, num_experts]
        
        return expert_weights
    
class RoutingNetwork_age(nn.Module):
    def __init__(self, shared_dim, age1_dim, age2_dim, num_experts):
        super().__init__()
        # 基础路由网络input_dim//2
        self.shared_layer = nn.Linear(shared_dim, num_experts)
        self.age1_layer = nn.Linear(age1_dim, num_experts)
        self.age2_layer = nn.Linear(age2_dim, num_experts)
        self.age1_set = ["0", "1-3", "4-7"]
        self.age2_set = ["8+"]

    def forward(self, inputs):
        shared_weights = self.shared_layer(inputs["shared"])
        specific_weights = []
        for i, age in enumerate(inputs["age"]):
            if age in self.age1_set:
                specific_weight = self.age1_layer(inputs["age1"][i])
            else:
                specific_weight = self.age2_layer(inputs["age2"][i])       
            specific_weights.append(specific_weight)
        
        specific_weights = torch.stack(specific_weights)
        sum_weights = shared_weights + specific_weights

        # 计算专家分配概率
        expert_weights = F.softmax(sum_weights, dim=1)
        
        return expert_weights
        
# 单模态多专家，路由机制由匹配属性指导, 不同年龄有不同的属性输入
class AttrRouteExperts_age(nn.Module):
    def __init__(self, modal, moe_num):
        super().__init__()
        self.modal = modal
        self.moe_num = moe_num
        if modal == "face":
            self.experts = nn.ModuleList([Resnet_Rnn_Backbone() for i in range(moe_num)])
            self.router = RoutingNetwork_age(89, 12, 2, moe_num)
        elif modal == "vocal":
            self.experts = nn.ModuleList([Spectrogram_Backbone_new() for i in range(moe_num)])
            self.router = RoutingNetwork_age(24, 20, 9, moe_num)

    def forward(self, inputs, attr_sim):
        # 获取路由权重
        expert_weights = self.router(attr_sim)  # [B, E]

        expert_ids = torch.argmax(expert_weights, dim=1)
        
        # 专家预测
        expert_outputs = [expert(inputs) for expert in self.experts]
        stack_expert_outputs = torch.stack(expert_outputs, dim=1)  # [B, E, 1]
        # 加权融合
        weighted_output = torch.sum(expert_weights.unsqueeze(-1) * stack_expert_outputs, dim=1)  # [B, 1]
        
        if self.training:
            attr_sim = torch.cat([attr_sim["shared"], attr_sim["age1"], attr_sim["age2"]], dim=1)
            return weighted_output, expert_outputs, expert_weights, expert_ids, attr_sim
        else:
            return weighted_output, expert_ids
        
# 多模态多专家，各专家两两独立融合
class MultiModalAttrRouteExperts_age(nn.Module):
    def __init__(self, face_moe, vocal_moe):
        super().__init__()
        self.face_moe = face_moe
        self.vocal_moe = vocal_moe
        self.face_experts = AttrRouteExperts_age("face", face_moe)
        self.vocal_experts = AttrRouteExperts_age("vocal", vocal_moe)
        self.fusion_experts = nn.ModuleList([nn.ModuleList([CrossAttnFusionModal() for j in range(vocal_moe)]) for i in range(face_moe)])
    def forward(self, inputs, face_attr_sim, vocal_attr_sim):
        output_dic = {"face":None, "vocal":None, "fusion":None}
        if not inputs["face"] is None:
            output_dic["face"],_ = self.face_experts(inputs, face_attr_sim)
        if not inputs["vocal"] is None:
            output_dic["vocal"],_ = self.vocal_experts(inputs, vocal_attr_sim)
        if (not inputs["face"] is None) and (not inputs["vocal"] is None):
            face_weights = self.face_experts.router(face_attr_sim)
            vocal_weights = self.vocal_experts.router(vocal_attr_sim)

            face_features = [self.face_experts.experts[i].get_feature(inputs) for i in range(self.face_moe)]
            vocal_features = [self.vocal_experts.experts[i].get_feature(inputs) for i in range(self.vocal_moe)]

            # 多模态融合
            fusion_outputs = [[self.fusion_experts[i][j](face_features[i], vocal_features[j]) for j in range(self.vocal_moe)]for i in range(self.face_moe)]
            stack_fusion_outputs = torch.stack([torch.cat(row, dim=1) for row in fusion_outputs], dim=1)
            fusion_weights = face_weights.unsqueeze(2) * vocal_weights.unsqueeze(1)
            
            # 聚合结果
            product = stack_fusion_outputs * fusion_weights
            sum_result = product.sum(dim=[1, 2])
            outputs = sum_result.unsqueeze(1)
            output_dic["fusion"] = outputs

        return output_dic