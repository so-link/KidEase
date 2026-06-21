import torch
import torch.nn.functional as F
import torch.nn as nn


def weighted_mse_loss(inputs, targets, weights=None):
    loss = (inputs - targets) ** 2
    if weights is not None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss


def weighted_l1_loss(inputs, targets, weights=None):
    loss = F.l1_loss(inputs, targets, reduction='none')
    if weights is not None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss


# Algorithm based on paper: Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity
# Reference open-source implementation (only for logic inspiration, no code copied):
# Repo: https://github.com/google-research/t5x.git
# License of reference repo: Apache 2.0
# This file is fully rewritten by ourselves.

def moe_aux_loss(
    gate_probs: torch.Tensor,
    selected_expert_indices: torch.Tensor,
    num_experts: int,
    aux_loss_coeff: float = 0.01
) -> torch.Tensor:
    """
    
    参数说明：
        gate_probs: 门控网络输出的概率分布，shape=(batch_size, num_experts)
                    （每个样本对所有专家的选择概率，已通过softmax归一化）
        selected_expert_indices: 每个样本最终选中的专家索引，shape=(batch_size,)
                    （每个样本对应1个专家索引，取值范围[0, num_experts-1]）
        num_experts: 专家总数（E）
        aux_loss_coeff: 辅助损失权重系数α，默认0.01（避免盖过主任务损失）
    
    返回：
        aux_loss: 标准化后的AUX辅助损失（标量Tensor）
    """
    batch_size = gate_probs.shape[0]  # 批次样本数
    
    #######################################
    # 1. 计算每个专家的平均门控概率 P_i（门控期望选中频率）
    #######################################
    avg_gate_probs = gate_probs.mean(dim=0)  # shape=(num_experts,)
    
    #######################################
    # 2. 计算每个专家的实际样本分配比例 f_i
    #######################################
    # 统计每个专家被分配的样本数
    expert_sample_counts = torch.bincount(
        selected_expert_indices,
        minlength=num_experts  # 确保未被选中的专家计数为0
    ).float()  # shape=(num_experts,)
    
    # 计算分配比例：专家i的样本数 / 总样本数
    expert_sample_ratio = expert_sample_counts / batch_size  # shape=(num_experts,)，sum=1
    
    #######################################
    # 3. 计算标准化AUX损失（核心：让实际分配与门控期望一致）
    #######################################
    aux_loss = aux_loss_coeff * num_experts * (expert_sample_ratio * avg_gate_probs).sum()
    
    return aux_loss