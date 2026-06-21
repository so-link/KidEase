from __future__ import absolute_import
import sys
import os
from torch.utils.data import DataLoader
from dataset.pain_dataset import PainDataset, WeightedPainDataset
from torchvision.transforms import ToTensor, Resize, Compose, Normalize, RandomHorizontalFlip, ColorJitter
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import torch
from torch.utils.data._utils.collate import default_collate
from model.resnet import Resnet_Rnn_Backbone
from dataset.data_transform import ConsistentCompose, VocalNormalize
from dataset.sampler import RegressionGroupSampler

# 自定义 collate_fn 来处理变长序列
def collate_time(batch):
    batch_data, batch_label, batch_info = {},[],[]
    for data_dic, label, info in batch:
        for key in data_dic:
            if not key in batch_data:
                batch_data[key] = []
            if key == "face_mask":
                batch_data[key].append(torch.tensor(data_dic[key]))
            elif key == "age":
                batch_data[key].append(torch.tensor(data_dic[key]))
            else:
                batch_data[key].append(torch.stack(data_dic[key], dim=0))
        batch_label.append(label)
        batch_info.append(info)

    return batch_data, torch.tensor(batch_label), batch_info

def collate_time_weight(batch):
    batch_data, batch_label, batch_weight, batch_info = {},[],[],[]
    for data_dic, label, weight, info in batch:
        for key in data_dic:
            if not key in batch_data:
                batch_data[key] = []
            if key == "face_mask":
                batch_data[key].append(torch.tensor(data_dic[key]))
            elif key == "age":
                batch_data[key].append(torch.tensor(data_dic[key]))
            elif key == "face_vector" or key == "vocal_vector" or key == 'vocal_new':
                batch_data[key].append(data_dic[key])
            else:
                batch_data[key].append(torch.stack(data_dic[key], dim=0))
        batch_label.append(label)
        batch_weight.append(weight)
        batch_info.append(info)

    if "face_vector" in batch_data.keys():
        batch_data["face_vector"] = torch.stack(batch_data["face_vector"])
    if "vocal_vector" in batch_data.keys():
        batch_data["vocal_vector"] = torch.stack(batch_data["vocal_vector"])
    if "vocal_new" in batch_data.keys():
        batch_data["vocal_new"] = torch.stack(batch_data["vocal_new"])

    return batch_data, torch.tensor(batch_label), torch.tensor(batch_weight), batch_info

def calculate_sequence_stats(data_loader, modal):
    """计算图片序列数据集的均值和标准差，处理data为图片list的情况"""
    channels_sum, channels_sqrd_sum, num_pixels = 0, 0, 0
    
    for data_list, _, _ in data_loader:  # data_list是一个图片列表
        data_list = data_list[modal]
        for seq_tensor in data_list:
            for img_tensor in seq_tensor:  # 遍历列表中的每张图片
                # 确保图片是正确的形状 [C, H, W]
                if len(img_tensor.shape) != 3:
                    continue
                    
                # 计算每张图片的统计量
                channels_sum += torch.sum(img_tensor, dim=[1, 2])  # 对H和W维度求和
                channels_sqrd_sum += torch.sum(img_tensor ** 2, dim=[1, 2])
                num_pixels += img_tensor.shape[1] * img_tensor.shape[2]  # 像素总数
    
    # 计算全局均值和标准差
    mean = channels_sum / num_pixels
    std = (channels_sqrd_sum / num_pixels - mean ** 2) ** 0.5

    return mean, std
    
def get_data(batch_size, data_info, data_path, modal_set, num_workers, centers, age, label_range, is_mp):
    train_transformer_set = {
        "face":
            ConsistentCompose([
                # # 数据增强操作
                # RandomHorizontalFlip(p=0.5),  # 水平翻转，50%概率
                # ColorJitter(
                #     brightness=0.2,    # 亮度变化范围±0.2
                #     contrast=0.2,      # 对比度变化范围±0.2
                #     saturation=0.1,    # 饱和度变化范围±0.1（表情数据可适当减小）
                #     hue=0.05           # 色调变化范围±0.05（表情数据建议小幅度）
                # ),
                Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.5113, 0.4297, 0.3817],
                    std=[0.2511, 0.2029, 0.1956]
                    )
                ]),
        "frame":
            ConsistentCompose([
                # 数据增强操作
                RandomHorizontalFlip(p=0.5),  # 水平翻转，50%概率
                ColorJitter(
                    brightness=0.2,    # 亮度变化范围±0.2
                    contrast=0.2,      # 对比度变化范围±0.2
                    saturation=0.1,    # 饱和度变化范围±0.1（表情数据可适当减小）
                    hue=0.05           # 色调变化范围±0.05（表情数据建议小幅度）
                ),
                # Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.2774, 0.2897, 0.2865],
                    std=[0.3117, 0.3147, 0.3172]
                    )
                ]),
        "vocal":
            ConsistentCompose([
                ToTensor(),
                VocalNormalize()
                ]),
        "mouth":
            ConsistentCompose([
                Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.5873, 0.4123, 0.3730],
                    std=[0.1577, 0.1534, 0.1363]
                    )
                ]),

    }
    val_transformer_set = {
        "face":
            ConsistentCompose([
                Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.5113, 0.4297, 0.3817],
                    std=[0.2511, 0.2029, 0.1956]
                    )
                ]),
        "frame":
            ConsistentCompose([
                # Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.2774, 0.2897, 0.2865],
                    std=[0.3117, 0.3147, 0.3172]
                    )
                ]),
        "vocal":
            ConsistentCompose([
                ToTensor(),
                VocalNormalize()
                ]),
        "mouth":
            ConsistentCompose([
                Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.5873, 0.4123, 0.3730],
                    std=[0.1577, 0.1534, 0.1363]
                    )
                ]),

    }
    train_set = PainDataset(data_info, data_path, modal_set, "train", centers=centers, age=age, transformer_set=train_transformer_set, label_range=label_range)
    val_set = PainDataset(data_info, data_path, modal_set, "val", centers=centers, age=age, transformer_set=val_transformer_set, label_range=label_range)

    collate_fn = collate_time

    if is_mp:
        train_loader = DataLoader(train_set, batch_size=batch_size, num_workers=num_workers, sampler=DistributedSampler(train_set), collate_fn=collate_fn)
        val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers, sampler=DistributedSampler(val_set, shuffle=False), collate_fn=collate_fn)
    else:
        # 不用多卡就用下面这个
        train_loader = DataLoader(train_set, batch_size=batch_size, num_workers=num_workers, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader

def get_data_moe(batch_size, data_info, data_path, modal_set, num_workers, centers, age, label_range, is_mp):
    moe_transformer_set = {
        "face":
            ConsistentCompose([
                Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.5113, 0.4297, 0.3817],
                    std=[0.2511, 0.2029, 0.1956]
                    )
                ]),
        "frame":
            ConsistentCompose([
                # Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.2774, 0.2897, 0.2865],
                    std=[0.3117, 0.3147, 0.3172]
                    )
                ]),
        "vocal":
            ConsistentCompose([
                ToTensor(),
                VocalNormalize()
                ])

    }
    train_set = PainDataset(data_info, data_path, modal_set, "train", centers=centers, age=age, transformer_set=moe_transformer_set, label_range=label_range)
    val_set = PainDataset(data_info, data_path, modal_set, "val", centers=centers, age=age, transformer_set=moe_transformer_set, label_range=label_range)

    collate_fn = collate_time

    if is_mp:
        train_loader = DataLoader(train_set, batch_size=batch_size,num_workers=num_workers, sampler=DistributedSampler(train_set), collate_fn=collate_fn)
        val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers, sampler=DistributedSampler(val_set, shuffle=False), collate_fn=collate_fn)
    else:
        # 不用多卡就用下面这个
        train_loader = DataLoader(train_set, batch_size=batch_size,num_workers=num_workers, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers, shuffle=False,collate_fn=collate_fn)

    return train_loader, val_loader

def get_data_weighted(batch_size, data_info, data_path, modal_set, num_workers, centers, age, is_mp):
    transformer_set = {
        "face":
            ConsistentCompose([
                # # 数据增强操作
                # RandomHorizontalFlip(p=0.5),  # 水平翻转，50%概率
                # ColorJitter(
                #     brightness=0.2,    # 亮度变化范围±0.2
                #     contrast=0.2,      # 对比度变化范围±0.2
                #     saturation=0.1,    # 饱和度变化范围±0.1（表情数据可适当减小）
                #     hue=0.05           # 色调变化范围±0.05（表情数据建议小幅度）
                # ),
                Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.5113, 0.4297, 0.3817],
                    std=[0.2511, 0.2029, 0.1956]
                    )
                ]),
        "frame":
            ConsistentCompose([
                # Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.2774, 0.2897, 0.2865],
                    std=[0.3117, 0.3147, 0.3172]
                    )
                ]),
        "vocal":
            ConsistentCompose([
                ToTensor(),
                VocalNormalize()
                ])

    }
    train_set = WeightedPainDataset(data_info, data_path, modal_set, "train", centers=centers, age=age, transformer_set=transformer_set)
    val_set = WeightedPainDataset(data_info, data_path, modal_set, "val", centers=centers, age=age, transformer_set=transformer_set)

    if is_mp:
        train_loader = DataLoader(train_set, batch_size=batch_size,num_workers=num_workers, sampler=DistributedSampler(train_set), collate_fn=collate_time_weight)
        val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers, sampler=DistributedSampler(val_set, shuffle=False), collate_fn=collate_time_weight)
    else:
        # 不用多卡就用下面这个
        train_loader = DataLoader(train_set, batch_size=batch_size,num_workers=num_workers, shuffle=True, collate_fn=collate_time_weight)
        val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers, shuffle=False,collate_fn=collate_time_weight)

    return train_loader, val_loader



if __name__ == "__main__":
    train_loader, val_loader = get_data_weighted(32, "/dataset/data.json", "/Pain_processed", ["face"], 8, ['广州', '上海', '北京', '河南', '西安', '湖南', '安徽', '重庆', '浙江'],"all", False)
    for inputs, labels, weights, info in train_loader:
        break