import json
from math import ceil
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import numpy as np
from scipy.ndimage import convolve1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import triang

def get_sorted_files_os(folder_path, video_id, video_version):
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
    
    # 返回完整路径
    return [os.path.join(folder_path, f) for f in sorted_files], seq_num
    
def load_img(path):
    return Image.open(path).convert('RGB')

def load_npy(path):
    return np.load(path)

def age_to_num(age_label, num_classes=4):
    age_dic = {"0":0,"1-3":1,"4-7":2,"8+":3}
    return age_dic[age_label]

class PainDataset(Dataset):
    def __init__(self, data_info, data_path, modal_set, set_type, centers, age, transformer_set, label_range=[0,10], is_mouth=False, label_type="reg"):
        """
        data_info: 数据相关信息json文件路径
        data_path: 数据存放路径
        modal_set: 模态集（face,vocal,frame）
        set_type: 数据集类型（train,val,test）
        centers: 中心名list（广州，北京，上海）
        age：年龄段（0,1-3,4-7,8+,all）
        transformer_set: 数据预处理操作
        label_range: 数据的标签范围
        is_mouth：是否需要嘴巴图片
        label_type: 标签类型（reg：回归标签， cls2：二分类标签，cls4：四分类标签）
        """
        self.data = []
        self.modal_set = modal_set
        self.is_mouth = is_mouth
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
                if is_mouth:
                    seq_dir = os.path.join(data_path, center, "mouth", item["age"], str(item["pain_level"]))
                    item[f"mouth_path"], item[f"mouth_seqnum"] = get_sorted_files_os(seq_dir, item["video_id"], item["video_version"])
                for modal in modal_set:
                    if modal == "vocal":
                        seq_dir = os.path.join(data_path, center, "raw_wav", item["age"], str(item["pain_level"]))
                    elif modal == "frame":
                        seq_dir = os.path.join(data_path, center, "frame_resize", item["age"], str(item["pain_level"]))
                    else:
                        seq_dir = os.path.join(data_path, center, modal, item["age"], str(item["pain_level"]))
                    item[f"{modal}_path"], item[f"{modal}_seqnum"] = get_sorted_files_os(seq_dir, item["video_id"], item["video_version"])
                self.data.append(item)

        self.transformer_set = transformer_set
        self.load_set = {
            "face": load_img,
            "frame": load_img,
            "mouth": load_img,
            "vocal": load_npy
        }
        self._get_distribute()
        # self.weights = self._prepare_weights(reweight="inverse", lds=True)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data = self.data[idx]
        seq_data = {}
        for modal in self.modal_set:
            seq = [self.load_set[modal](path) for path in data[f"{modal}_path"]]
            transformer = self.transformer_set[modal]
            seq_data[modal] = transformer(seq)

        if self.is_mouth:
            seq = [self.load_set["mouth"](path) for path in data[f"mouth_path"]]
            if len(seq) == 0:
                seq.append(Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8)).convert("RGB"))
            transformer = self.transformer_set["mouth"]
            seq_data["mouth"] = transformer(seq)

        seq_data["age"] = age_to_num(data["age"])
        
        if len(self.modal_set) > 1:
            face_mask = []
            for i in data["vocal_seqnum"]:
                if i not in data["face_seqnum"]:
                    face_mask.append(0)
                else:
                    face_mask.append(1)
            seq_data["face_mask"] = face_mask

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
    
    def _prepare_weights(self, reweight, max_target=10, lds=False, lds_kernel='gaussian', lds_ks=5, lds_sigma=2):
        assert reweight in {'none', 'inverse', 'sqrt_inv'}
        assert reweight != 'none' if lds else True, \
            "Set reweight to \'sqrt_inv\' (default) or \'inverse\' when using LDS"

        value_dict = {x: 0 for x in range(max_target)}
        labels = [item["label"] for item in self.data]
        for label in labels:
            value_dict[min(max_target - 1, int(label))] += 1
        if reweight == 'sqrt_inv':
            value_dict = {k: np.sqrt(v) for k, v in value_dict.items()}
        elif reweight == 'inverse':
            value_dict = {k: np.clip(v, 5, 1000) for k, v in value_dict.items()}  # clip weights for inverse re-weight
        num_per_label = [value_dict[min(max_target - 1, int(label))] for label in labels]
        if not len(num_per_label) or reweight == 'none':
            return None
        print(f"Using re-weighting: [{reweight.upper()}]")

        if lds:
            lds_kernel_window = get_lds_kernel_window(lds_kernel, lds_ks, lds_sigma)
            print(f'Using LDS: [{lds_kernel.upper()}] ({lds_ks}/{lds_sigma})')
            smoothed_value = convolve1d(
                np.asarray([v for _, v in value_dict.items()]), weights=lds_kernel_window, mode='constant')
            num_per_label = [smoothed_value[min(max_target - 1, int(label))] for label in labels]

        weights = [np.float32(1 / x) for x in num_per_label]
        scaling = len(weights) / np.sum(weights)
        weights = [scaling * x for x in weights]
        self.weights = weights
        print(weights)

    def _get_distribute(self):
        labels = [item["label"] for item in self.data]
        seg = [0.5, 3.5, 6.5, 10]
        seg_count = [0 for i in range(4)]
        for label in labels:
            for i, s in enumerate(seg):
                if label < s:
                    seg_count[i] += 1
                    break
        print(seg_count)

class WeightedPainDataset(Dataset):
    def __init__(self, data_info, data_path, modal_set, set_type, centers, age, transformer_set, is_mouth=False, label_type="reg"):
        """
        data_info: 数据相关信息json文件路径
        data_path: 数据存放路径
        modal_set: 模态集（face,vocal,frame）
        set_type: 数据集类型（train,val,test）
        centers: 中心名list（广州，北京，上海）
        age：年龄段（0,1-3,4-7,8+,all）
        transformer_set: 数据预处理操作
        is_mouth：是否需要嘴巴图片
        label_type: 标签类型（reg：回归标签， cls2：二分类标签，cls4：四分类标签）
        """
        self.data = []
        self.modal_set = modal_set
        self.is_mouth = is_mouth
        self.label_type = label_type
        with open(data_info, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for center in centers:
            # 往数据中加入数据路径信息
            for item in data[center][set_type]:
                if age != "all":
                    if item["age"] != age:
                        continue
                if is_mouth:
                    seq_dir = os.path.join(data_path, center, "mouth", item["age"], str(item["pain_level"]))
                    item[f"mouth_path"], item[f"mouth_seqnum"] = get_sorted_files_os(seq_dir, item["video_id"], item["video_version"])
                for modal in modal_set:
                    if modal == "vocal":
                        seq_dir = os.path.join(data_path, center, "raw_wav", item["age"], str(item["pain_level"]))
                    elif modal == "frame":
                        seq_dir = os.path.join(data_path, center, "frame_resize", item["age"], str(item["pain_level"]))
                    else:
                        seq_dir = os.path.join(data_path, center, modal, item["age"], str(item["pain_level"]))
                    item[f"{modal}_path"], item[f"{modal}_seqnum"] = get_sorted_files_os(seq_dir, item["video_id"], item["video_version"])
                self.data.append(item)

        self.transformer_set = transformer_set
        self.load_set = {
            "face": load_img,
            "frame": load_img,
            "mouth": load_img,
            "vocal": load_npy
        }
        self.weights = self._prepare_weights(reweight="sqrt_inv")

        if "face" in self.modal_set:
            face_vectors_dic = torch.load("/your_save_path/face_features.pt")[set_type]
            self.face_vectors = {}
            for item in face_vectors_dic:
                self.face_vectors[item["name"]] = item["feature"]
        
        if "vocal" in self.modal_set:
            vocal_vectors_dic = torch.load("/your_save_path/vocal_features.pt")[set_type]
            self.vocal_vectors = {}
            for item in vocal_vectors_dic:
                self.vocal_vectors[item["name"]] = item["feature"]
            vocal_new_dic = torch.load("/your_save_path/vocal_processed.pt")[set_type]
            self.vocal_new = {}
            for item in vocal_new_dic:
                self.vocal_new[item["name"]] = item["feature"]
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data = self.data[idx]
        seq_data = {}
        for modal in self.modal_set:
            seq = [self.load_set[modal](path) for path in data[f"{modal}_path"]]
            transformer = self.transformer_set[modal]
            seq_data[modal] = transformer(seq)

        if self.is_mouth:
            seq = [self.load_set["mouth"](path) for path in data[f"mouth_path"]]
            if len(seq) == 0:
                seq.append(Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8)).convert("RGB"))
            transformer = self.transformer_set["mouth"]
            seq_data["mouth"] = transformer(seq)

        seq_data["age"] = age_to_num(data["age"])
        
        if len(self.modal_set) > 1:
            face_mask = []
            for i in data["vocal_seqnum"]:
                if i not in data["face_seqnum"]:
                    face_mask.append(0)
                else:
                    face_mask.append(1)
            seq_data["face_mask"] = face_mask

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
        
        name = f"{data['video_id']}_v{data['video_version']}"
        if "face" in self.modal_set:
            seq_data["face_vector"] = self.face_vectors[name]
        if "vocal" in self.modal_set:
            seq_data["vocal_vector"] = self.vocal_vectors[name]
            seq_data["vocal_new"] = self.vocal_new[name]
            
        return seq_data, label, self.weights[idx], {"name":name, "age":data["age"]}  # 返回序列数据，样本标签(归一化处理)，样本信息
    
    def _prepare_weights(self, reweight, max_target=10, lds=False, lds_kernel='gaussian', lds_ks=5, lds_sigma=2):
        assert reweight in {'none', 'inverse', 'sqrt_inv'}
        assert reweight != 'none' if lds else True, \
            "Set reweight to \'sqrt_inv\' (default) or \'inverse\' when using LDS"

        value_dict = {x: 0 for x in range(max_target)}
        labels = [item["label"] for item in self.data]
        for label in labels:
            value_dict[min(max_target - 1, int(label))] += 1
        if reweight == 'sqrt_inv':
            value_dict = {k: np.sqrt(v) for k, v in value_dict.items()}
        elif reweight == 'inverse':
            value_dict = {k: np.clip(v, 5, 1000) for k, v in value_dict.items()}  # clip weights for inverse re-weight
        num_per_label = [value_dict[min(max_target - 1, int(label))] for label in labels]
        # if not len(num_per_label) or reweight == 'none':
        #     return None
        print(f"Using re-weighting: [{reweight.upper()}]")

        if lds:
            lds_kernel_window = get_lds_kernel_window(lds_kernel, lds_ks, lds_sigma)
            print(f'Using LDS: [{lds_kernel.upper()}] ({lds_ks}/{lds_sigma})')
            smoothed_value = convolve1d(
                np.asarray([v for _, v in value_dict.items()]), weights=lds_kernel_window, mode='constant')
            num_per_label = [smoothed_value[min(max_target - 1, int(label))] for label in labels]

        weights = [np.float32(1 / x) for x in num_per_label]
        scaling = len(weights) / np.sum(weights)
        weights = [scaling * x for x in weights]
        for key in value_dict:
            if lds:
                weight = smoothed_value[key]
            else:
                weight = value_dict[key]
            if weight != 0:
                weight = (1 / weight) * scaling
            print(f"{key}~{key+1}:样本量：{value_dict[key]}, 权重：{weight}")
        return weights
    
def get_lds_kernel_window(kernel, ks, sigma):
    assert kernel in ['gaussian', 'triang', 'laplace']
    half_ks = (ks - 1) // 2
    if kernel == 'gaussian':
        base_kernel = [0.] * half_ks + [1.] + [0.] * half_ks
        kernel_window = gaussian_filter1d(base_kernel, sigma=sigma) / max(gaussian_filter1d(base_kernel, sigma=sigma))
    elif kernel == 'triang':
        kernel_window = triang(ks)
    else:
        laplace = lambda x: np.exp(-abs(x) / sigma) / (2. * sigma)
        kernel_window = list(map(laplace, np.arange(-half_ks, half_ks + 1))) / max(map(laplace, np.arange(-half_ks, half_ks + 1)))

    return kernel_window

    
# 评估random模型专用
class Random_EVAL_PainDataset(Dataset):
    def __init__(self, data_info, set_type, centers):
        """
        data_info: 数据相关信息json文件路径
        set_type: 数据集类型（train,val,test）
        centers: 中心名list（广州，北京，上海）
        """
        self.data = []
        with open(data_info, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for center in centers:
            self.data.extend(data[center][set_type])
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data = self.data[idx]
        return data["label"], data["age"]

if __name__ == "__main__":
    from torchvision.transforms import ToTensor, Resize, Normalize
    import sys
    from dataset.data_transform import ConsistentCompose, VocalNormalize
    transformer_set = {
        "face":
            ConsistentCompose([
                Resize([224,224]),
                ToTensor(),
                Normalize(
                    mean=[0.5113, 0.4297, 0.3817],
                    std=[0.2511, 0.2029, 0.1956]
                    )
                ]),
        "vocal":
            ConsistentCompose([
                ToTensor(),
                VocalNormalize()
                ])

    }
    ds = PainDataset("/dataset/data.json", "/Pain_processed", ["face", "vocal"], "train", ['广州', '上海', '北京', '河南', '西安', '湖南', '安徽', '重庆', '浙江'],"all", transformer_set)
    weights = ds._prepare_weights("inverse", lds=True)
    print(weights)
