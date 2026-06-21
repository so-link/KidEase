import json
import os.path
from torch.utils import data
import glob
import os
from PIL import Image
import numpy as np
import torch
import torchvision


def get_sorted_files_os(folder_path, video_id, video_version, exp_num=10):
    # 读取文件夹中的所有文件
    all_files = os.listdir(folder_path)
    
    # 筛选文件
    filtered_files = [f for f in all_files 
                    if f.startswith(f"{video_id}_v{video_version}") and os.path.isfile(os.path.join(folder_path, f))]
    
    # 定义排序函数
    def sort_key(filename):
        try:
            # 提取s后面的数字
            parts = filename.split('_')
            s_part = next((p for p in parts if p.startswith('s')), None)
            if s_part:
                number_str = s_part[1:]  # 去掉s
                return int(number_str)
            return -1
        except (ValueError, IndexError):
            return -1
    
    # 排序
    sorted_files = sorted(filtered_files, key=sort_key)

    # 获取序列号
    seq_num = [sort_key(f) for f in sorted_files]

    real_num = len(seq_num)
    imgs_path = [os.path.join(folder_path, f) for f in sorted_files]
    if real_num < exp_num:
        for i in range(exp_num - real_num):
            imgs_path.append(imgs_path[-1])
    elif real_num > exp_num:
        imgs_path = imgs_path[:exp_num]
    
    # 返回完整路径
    return imgs_path

def load_img(path):
    return Image.open(path).convert('RGB')

def load_npy(path):
    return np.load(path)

def age_to_num(age_label, num_classes=4):
    age_dic = {"0":0,"1-3":1,"4-7":2,"8+":3}
    return age_dic[age_label]

class PainDataset(data.Dataset):
    def __init__(self, data_info, data_path, modal_set, set_type, centers, age, transformer_set, label_range=[0,10], label_type="reg"):
        """
        data_info: 数据相关信息json文件路径
        data_path: 数据存放路径
        modal_set: 模态集（face,vocal,frame）
        set_type: 数据集类型（train,val,test）
        centers: 中心名list（广州，北京，上海）
        age：年龄段（0,1-3,4-7,8+,all）
        transformer_set: 数据预处理操作
        label_range: 数据的标签范围
        label_type: 标签类型（reg：回归标签， cls2：二分类标签，cls4：四分类标签）
        """
        self.data = []
        self.modal_set = modal_set
        self.label_type = label_type
        with open(data_info, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for center in centers:
            # 往数据中加入数据路径信息
            for item in data[center][set_type]:
                if age != "all":
                    if item["age"] != age:
                        continue
                if  not (label_range[0] <= item["label"] < label_range[1]):
                    continue
                for modal in modal_set:
                    if modal == "vocal":
                        seq_dir = os.path.join(data_path, center, "raw_wav", item["age"], str(item["pain_level"]))
                    elif modal == "frame":
                        seq_dir = os.path.join(data_path, center, "frame_resize", item["age"], str(item["pain_level"]))
                    else:
                        seq_dir = os.path.join(data_path, center, modal, item["age"], str(item["pain_level"]))
                    item[f"{modal}_path"] = get_sorted_files_os(seq_dir, item["video_id"], item["video_version"])
                self.data.append(item)

        self.transformer_set = transformer_set
        self.load_set = {
            "face": load_img,
            "frame": load_img,
            "vocal": load_npy
        }
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data = self.data[idx]
        seq_data = {}
        for modal in self.modal_set:
            seq = [self.load_set[modal](path) for path in data[f"{modal}_path"]]
            transformer = self.transformer_set[modal]
            seq_data[modal] = torch.stack([transformer(img) for img in seq])

        seq_data["age"] = age_to_num(data["age"])

        if self.label_type == "reg":
            label = data["label"]/10
        elif self.label_type == "cls2":
            if data["label"] <= 3:
                label = 0
            else:
                label = 1
        elif self.label_type == "cls4":
            if data["label"] <= 0.5:
                label = 0
            elif data["label"] <= 3.5:
                label = 1
            elif data["label"] <= 6.5:
                label = 2
            else:
                label = 3
                
        return seq_data, label, {"name":f"{data['video_id']}_v{data['video_version']}", "age":data["age"]}  # 返回序列数据，样本标签(归一化处理)，样本信息
    
def pain_data_loader():
    
    test_transform = {"face": torchvision.transforms.Compose(
        [
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711)
            ),
            torchvision.transforms.Resize(
                size=224,
                interpolation=torchvision.transforms.InterpolationMode.BICUBIC,
                max_size=None,
                antialias=None
            ),
            torchvision.transforms.CenterCrop(size=(224, 224))
        ])}
    
    train_data = PainDataset("/dataset/data.json", "/Pain_processed", ["face"], "train", ['广州', '上海', '北京', '河南', '西安', '湖南', '安徽', '重庆', '浙江'],"all",test_transform)
    val_data = PainDataset("/dataset/data.json", "/Pain_processed", ["face"], "val", ['广州', '上海', '北京', '河南', '西安', '湖南', '安徽', '重庆', '浙江'],"all",test_transform)
    test_data = PainDataset("/dataset/data.json", "/Pain_processed", ["face"], "test", ['广州', '上海', '北京', '河南', '西安', '湖南', '安徽', '重庆', '浙江'],"all",test_transform)
    return [train_data,val_data,test_data]