import torch
import torch.nn as nn
import torch.nn.functional as F
from .regressor import Regressor
from .attention import FeatureAwareAttention
import os

def get_feature_extractor(face_extractor_path,audio_extractor_path,face_extractor_class,audio_extractor_class):
    def freeze_module(module):
        """冻结模块的所有参数"""
        for param in module.parameters():
            param.requires_grad = False
    # 加载并冻结人脸特征提取器
    face_extractor = face_extractor_class()
    if face_extractor_path and os.path.exists(face_extractor_path):
        face_extractor.load_state_dict(torch.load(face_extractor_path)["state_dict"])
        print(f"成功加载人脸特征提取器权重: {face_extractor_path}")
    else:
        print(f"警告: 未找到人脸特征提取器权重文件，使用随机初始化参数")
    
    # 加载并冻结声音特征提取器
    audio_extractor = audio_extractor_class()
    if audio_extractor_path and os.path.exists(audio_extractor_path):
        audio_extractor.load_state_dict(torch.load(audio_extractor_path)["state_dict"])
        print(f"成功加载声音特征提取器权重: {audio_extractor_path}")
    else:
        print(f"警告: 未找到声音特征提取器权重文件，使用随机初始化参数")
    
    freeze_module(face_extractor)
    freeze_module(audio_extractor)
    print("已冻结人脸和声音特征提取器的参数")

    return face_extractor, audio_extractor


class CrossAttnFusionModal(nn.Module):
    def __init__(self, face_dim=128, audio_dim=128):
        super().__init__()
        self.face_dim = face_dim
        self.audio_dim = audio_dim

        self.attn_face2audio = FeatureAwareAttention(face_dim, audio_dim)
        self.attn_audio2face = FeatureAwareAttention(audio_dim, face_dim)
        self.regressor = Regressor(face_dim + audio_dim, (face_dim + audio_dim)//2)
    
    def forward(self, face_features, audio_features):
        attn_audio_features,_ = self.attn_face2audio(face_features, audio_features)
        attn_face_features,_ = self.attn_audio2face(audio_features, face_features)

        concat_features = torch.cat([attn_face_features, attn_audio_features], dim=1)
        output = self.regressor(concat_features)

        return output
    
    def get_feature(self, face_features, audio_features):
        attn_audio_features,_ = self.attn_face2audio(face_features, audio_features)
        attn_face_features,_ = self.attn_audio2face(audio_features, face_features)

        concat_features = torch.cat([attn_face_features, attn_audio_features], dim=1)
        
        return concat_features

def freeze_module(module):
    """冻结模块的所有参数"""
    for param in module.parameters():
        param.requires_grad = False

def unfreeze_module(module):
    """解冻模块的所有参数"""
    for param in module.parameters():
        param.requires_grad = True

class MultiModalFusionModel(nn.Module):
    """
    多模态融合模型：加载预训练的人脸和声音特征提取器，冻结参数，并接入自定义融合模型
    """
    def __init__(self, 
                 face_extractor_path, 
                 audio_extractor_path,
                 face_extractor,
                 audio_extractor,
                 fusion_model,
                 freeze_extractors=True,
                 age_input=False,
                 face_dim=128,
                 audio_dim=128):
        """
        参数:
            face_extractor_path: 人脸特征提取器的权重路径
            audio_extractor_path: 声音特征提取器的权重路径
            face_extractor_class: 人脸特征提取器
            audio_extractor_class: 声音特征提取器
            fusion_model: 融合模型实例
            freeze_extractors: 是否冻结特征提取器的参数
            face_dim: 人脸特征维度
            audio_dim: 声音特征维度
        """
        super().__init__()
        self.freeze_extractors = freeze_extractors
        # 加载并冻结人脸特征提取器
        self.face_extractor = face_extractor
        if face_extractor_path and os.path.exists(face_extractor_path):
            self.face_extractor.load_state_dict(torch.load(face_extractor_path)["state_dict"])
            print(f"成功加载人脸特征提取器权重: {face_extractor_path}")
        else:
            print(f"警告: 未找到人脸特征提取器权重文件，使用随机初始化参数")
        
        # 加载并冻结声音特征提取器
        self.audio_extractor = audio_extractor
        if audio_extractor_path and os.path.exists(audio_extractor_path):
            self.audio_extractor.load_state_dict(torch.load(audio_extractor_path)["state_dict"])
            print(f"成功加载声音特征提取器权重: {audio_extractor_path}")
        else:
            print(f"警告: 未找到声音特征提取器权重文件，使用随机初始化参数")
        
        # 冻结特征提取器参数
        if freeze_extractors:
            freeze_module(self.face_extractor)
            freeze_module(self.audio_extractor)
            print("已冻结人脸和声音特征提取器的参数")
        
        # 设置融合模型
        self.fusion_model = fusion_model

        self.age_input = age_input
        
    # def freeze_module(self, module):
    #     """冻结模块的所有参数"""
    #     for param in module.parameters():
    #         param.requires_grad = False
            
    # def unfreeze_module(self, module):
    #     """解冻模块的所有参数"""
    #     for param in module.parameters():
    #         param.requires_grad = True
            
    def forward(self, mutil_input):
        if self.freeze_extractors:
            # 特征提取
            with torch.no_grad():  # 确保不计算提取器的梯度
                face_features = self.face_extractor.get_feature(mutil_input)
                audio_features = self.audio_extractor.get_feature(mutil_input)
        else:
            face_features = self.face_extractor.get_feature(mutil_input)
            audio_features = self.audio_extractor.get_feature(mutil_input)
 
        # 融合处理
        if self.age_input:
            output = self.fusion_model(face_features, audio_features, torch.stack(mutil_input["age"]))
        else:
            output = self.fusion_model(face_features, audio_features)
        
        return output
    
    def get_feature(self, mutil_input):
        if self.freeze_extractors:
            # 特征提取
            with torch.no_grad():  # 确保不计算提取器的梯度
                face_features = self.face_extractor.get_feature(mutil_input)
                audio_features = self.audio_extractor.get_feature(mutil_input)
        features = self.fusion_model.get_feature(face_features, audio_features)
        concat_features = torch.cat([face_features, audio_features], dim=1)
        return concat_features


