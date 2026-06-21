import sys
import random
from retinaface import RetinaFace
import cv2
from PIL import Image
import os
import face_alignment
import sys
import numpy as np
from math import acos,pi,sqrt
from torchvision.transforms import Compose, InterpolationMode, CenterCrop, ToTensor, Normalize, Resize
import torch
from emoclip import VClip
import torchaudio
from torchlibrosa.stft import Spectrogram, LogmelFilterBank
import torchaudio.transforms as T
import moviepy.editor as mped
from msclap import CLAP

clip_checkpoints = {"face": "your_save_path/downstream.pth",
                    "vocal": "your_save_path/CLAP_weights_2023.pth"}
attr_checkpoints = {"face": "your_save_path/age_attr_dic.pt",
                    "vocal": "your_save_path/age_attr_dic.pt"}
attr_type_checkpoints = {"face": {"0-7": "your_save_path/age0-7_attr_dic.pt", "8+": "your_save_path/age8+_attr_dic.pt"},
                         "vocal": {"0-7": "your_save_path/age0-7_attr_dic.pt", "8+": "your_save_path/age8+_attr_dic.pt"}}
attr_range_checkpoints = {"face": {"0-7": "your_save_path/face/age0-7_attr_range.pt", "8+": "your_save_path/face/age8+_attr_range.pt"},
                         "vocal": {"0-7": "your_save_path/vocal/age0-7_attr_range.pt", "8+": "your_save_path/vocal/age8+_attr_range.pt"}}


# 总预处理模型
class Data_processor():
    def __init__(self) -> None:
        self.face_processor = Face_processor(clip_checkpoints["face"], attr_checkpoints["face"])
        self.vocal_processor = Vocal_processor(clip_checkpoints["vocal"], attr_checkpoints["vocal"])
    def video2input(self, video_path, age):
        input = {}
        face_list = self.face_processor.video2face(video_path)
        if face_list is None or len(face_list) == 0:
            input["face"] = None
            input["face_attr_sim"] = None
            input["face_topk_attr"] = None
        else:
            face_dic = self.face_processor.face2tensor(face_list, age)
            face_dic["face_attr_sim"]["age"] = age
            input["face_topk_attr"] = face_dic["face_topk_attr"]
            input["face_attr_sim"] = face_dic["face_attr_sim"]
            input["face"] = face_dic["face"]
        audio_np, sr = self.vocal_processor.video2vocal(video_path)
        if audio_np is None:
            input["vocal"] = None
            input["vocal_attr_sim"] = None
            input["vocal_topk_attr"] = None
        else:
            vocal_dic = self.vocal_processor.vocal2tensor(audio_np, sr, age)
            vocal_dic["vocal_attr_sim"]["age"] = age
            input["vocal_topk_attr"] = vocal_dic["vocal_topk_attr"]
            input["vocal_attr_sim"] = vocal_dic["vocal_attr_sim"]
            input["vocal"] = vocal_dic["vocal"]
        return input

# 人脸预处理模型
class Face_processor():
    def __init__(self, clip_path, attr_path) -> None:
        # 加载人脸识别模型和人脸关键点识别模型
        # xdh注释以下实例化
        self.face_detector = RetinaFace()
        self.point_detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.THREE_D, flip_input=False,device="cuda")
        # 加载人脸clip模型与文本属性
        self.clip, self.attr_features, self.attr_text = self.load_clip_attr(clip_path, attr_path)
        self.attr_type = {"0-7":torch.load(attr_type_checkpoints["face"]["0-7"]), "8+":torch.load(attr_type_checkpoints["face"]["8+"])}
        self.attr_range = {"0-7":torch.load(attr_range_checkpoints["face"]["0-7"], weights_only=False), "8+":torch.load(attr_range_checkpoints["face"]["8+"], weights_only=False)}
        self.clip_transform = Compose([
            ToTensor(),
            Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711)
            ),
            Resize(
                size=224,
                interpolation=InterpolationMode.BICUBIC,
                max_size=None,
                antialias=None
            ),
            CenterCrop(size=(224, 224))
        ])
        self.model_transform = Compose([
            Resize([224,224]),
            ToTensor(),            
            Normalize(
                mean=[0.5113, 0.4297, 0.3817],
                std=[0.2511, 0.2029, 0.1956]
                ),
        ])

    def load_clip_attr(self, clip_path, attr_path):
        clip = VClip()
        clip = torch.nn.DataParallel(clip).cuda()
        pre_trained_dict = torch.load(clip_path)
        clip.load_state_dict(pre_trained_dict)
        clip = clip.module
        clip.eval()

        attr_features = {}
        attr_text = {}
        age_attr_dic = torch.load(attr_path)
        for key in age_attr_dic:
            attr_features[key] = torch.stack(age_attr_dic[key]["features"]).cuda()
            attr_text[key] = age_attr_dic[key]["text"]

        return clip, attr_features, attr_text

    def face2tensor(self, face_list, age):
        clip_tensor = []
        model_tensor = []
        for face in face_list:
            clip_tensor.append(self.clip_transform(face))
            model_tensor.append(self.model_transform(face))
        clip_tensor = torch.stack(clip_tensor).cuda().unsqueeze(0)
        clip_tensor = self.clip.encode_video(clip_tensor)
        clip_tensor = clip_tensor / clip_tensor.norm(dim=1, keepdim=True)
        
        attr_sim = {}
        for key in self.attr_features:
            attr_sim[key] = self.clip.cos_sim(self.attr_features[key], clip_tensor)
        face_input = {"face_topk_attr": self.get_topk_attr(clip_tensor, age), "face_attr_sim": attr_sim,"face":torch.stack(model_tensor).cuda().unsqueeze(0)}
        return face_input
    
    def get_topk_attr(self, clip_tensor, age, topk=10):
        """
        计算疼痛/不痛文本与输入特征的相似度，返回topk个文本-相似度字典
        返回格式: {"pain": {text1: sim1, ...}, "painless": {text1: sim1, ...}}
        """
        age1_set = ["0", "1-3", "4-7"]
        age2_set = ["8+"]
        age = age[0]  # 取年龄分组
        
        # 1. 根据年龄分组，获取对应 疼痛/不痛 的文本特征张量 + 原始文本
        if age in age1_set:
            # 不痛
            painless_text_tensor = torch.stack(self.attr_type["0-7"]["painless"]["features"]).cuda()
            painless_text_list = self.attr_type["0-7"]["painless"]["text"]
            # 疼痛
            pain_text_tensor = torch.stack(self.attr_type["0-7"]["pain"]["features"]).cuda()
            pain_text_list = self.attr_type["0-7"]["pain"]["text"]
            
        elif age in age2_set:
            # 不痛
            painless_text_tensor = torch.stack(self.attr_type["8+"]["painless"]["features"]).cuda()
            painless_text_list = self.attr_type["8+"]["painless"]["text"]
            # 疼痛
            pain_text_tensor = torch.stack(self.attr_type["8+"]["pain"]["features"]).cuda()
            pain_text_list = self.attr_type["8+"]["pain"]["text"]
            
        else:
            # 未知年龄分组，返回空字典
            return {"pain": {}, "painless": {}}

        # 2. 计算余弦相似度（你原代码漏写了括号和pain_tensor，已修复）
        painless_sim = self.clip.cos_sim(painless_text_tensor, clip_tensor)  # [N, 1]
        pain_sim = self.clip.cos_sim(pain_text_tensor, clip_tensor)

        # 3. 把相似度展平为一维（cos_sim输出通常是二维，方便排序）
        painless_sim = painless_sim.squeeze().cpu().detach().numpy()  # 转为numpy数组
        pain_sim = pain_sim.squeeze().cpu().detach().numpy()

        # ---------------- 核心：最大最小值归一化 → 0~1 → ×10 → 0~10 ----------------
        def normalize_sim(text_list, sim_array, age):
            normalized = []
            for text, sim in zip(text_list, sim_array):
                min_val, max_val = self.attr_range[age][text]
                if max_val == min_val:
                    norm_val = 0.0
                else:
                    norm_val = (sim - min_val) / (max_val - min_val)
                
                # 强制限制 0~1，然后乘以 10 变成 0~10
                norm_val = np.clip(norm_val, 0.0, 1.0)
                norm_val = norm_val * 10  # 范围变为 0~10
                
                normalized.append(norm_val)
            return np.array(normalized)

        # 执行归一化（0~10 范围）
        if age in age1_set:
            painless_sim_norm = normalize_sim(painless_text_list, painless_sim, "0-7")
            pain_sim_norm = normalize_sim(pain_text_list, pain_sim, "0-7")
        elif age in age2_set:
            painless_sim_norm = normalize_sim(painless_text_list, painless_sim, "8+")
            pain_sim_norm = normalize_sim(pain_text_list, pain_sim, "8+")

        # ---------------- 工具函数：取TopK文本和相似度 ----------------
        def get_topk_dict(text_list, sim_array, k):
            """输入文本列表+相似度数组，返回按相似度降序的topk字典{text: sim}"""
            # 绑定文本和相似度
            text_sim_pairs = list(zip(text_list, sim_array))
            # 按相似度降序排序
            text_sim_pairs.sort(key=lambda x: x[1], reverse=True)
            # 取前k个，转字典
            topk_pairs = text_sim_pairs[:k]
            return {text: round(float(sim), 1) for text, sim in topk_pairs}

        # 4. 分别获取疼痛、不痛的TopK
        pain_topk = get_topk_dict(pain_text_list, pain_sim_norm, topk)
        painless_topk = get_topk_dict(painless_text_list, painless_sim_norm, topk)

        # 5. 按要求格式返回
        return {
            "pain": pain_topk,
            "painless": painless_topk
        }

    def video2face(self, video_path, second=1):
            """
            函数功能：从视频中提取人脸
            video_path：视频路径
            second：视频截取间隔，默认为1秒1张人脸
            返回人脸
            """
            
            # 打开视频，获取其fps参数计算截取间隔
            cap = cv2.VideoCapture(video_path)
            step = round(cap.get(cv2.CAP_PROP_FPS) * second)
            frame_count = 0
            second_count = 0
            # 初始化人脸框和旋转角度
            last_face_box = None
            angle = 0
            # 初始化总帧数和可用帧数
            all_num = 0
            available_num = 0

            face_list = []

            # # 清除显存缓存
            # torch.cuda.empty_cache()
            try:
                # 读取视频帧
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or second_count>=10:
                        break
                    if frame_count % step == 0:
                        # cv2打开为BGR格式，需要转成RGB格式
                        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        # 识别人脸并选出最大那张
                        # xdh替换成现在的用法
                        face_boxes = self.face_detector.predict(image_rgb, 0.7)
                        # face_boxes = self.predict(image_rgb, 0.7)  # 调用类内封装的predict方法
                        if len(face_boxes) > 0:
                            face_box = self.find_largest_area(face_boxes)
                            # # 目标检测计算该人脸框与上次人脸框的IOU
                            # iou = 1
                            # if last_face_box is None:
                            #     last_face_box = face_box
                            # else:
                            #     iou = self.compute_iou(face_box, last_face_box)

                            # if iou > 0:
                            #     last_face_box = face_box

                            # 获取图像的高度和宽度
                            height, width = image_rgb.shape[:2]
                            # 限制坐标不小于 0 且不超过图像的大小的人脸框
                            x1 = max(0, face_box['x1'])
                            y1 = max(0, face_box['y1'])
                            x2 = min(width, face_box['x2'])
                            y2 = min(height, face_box['y2'])
                            face_rgb = image_rgb[y1:y2, x1:x2,:]
                            # 计算人脸中心，和截取正方形框的长度
                            center = ((x2+x1) // 2, (y2+y1) // 2)
                            length = max((x2 - x1), (y2-y1))
                            min_length = min((x2 - x1), (y2-y1))

                            # 图片过小，无意义，且会报错
                            if min_length > 50:
                                # 防止图片过大，导致显存爆炸
                                if length > 600:
                                    scale = 600 / length
                                    face_rgb = self.downsample_image(face_rgb, scale)

                                # 在人脸图片提取关键点
                                all_landmarks = self.point_detector.get_landmarks(face_rgb)
                                if all_landmarks is not None:
                                    # 只要关键点的x，y维度
                                    all_landmarks = [arr[:, :2] for arr in all_landmarks]
                                    # 获取面积最大的关键点
                                    landmarks = self.find_largest_landmarks(all_landmarks)
                                    # 计算旋转角度
                                    angle = self.face_rotate_angle(landmarks)
                                
                                # 旋转图像
                                if angle != 0:
                                    image_rgb = self.rotate_image(image_rgb, center, angle)

                                # 截取人脸并放到list中
                                face = self.crop_image_with_black_fill(image_rgb, center, length)
                                face = Image.fromarray(face)
                                face_list.append(face)
                                available_num += 1
                            
                        second_count += second
                        all_num += 1

                    frame_count += 1
                cap.release()
            except Exception as e:
                print(e)
                print(f"处理{video_path}出错")
                return None
            
            return face_list
    
    def find_largest_area(self, faces):
        """
        找出面积最大的矩形框
        """
        max_area = 0
        largest_face = None
        for face in faces:
            x1, y1, x2, y2 = (face['x1'],face['y1'],face['x2'],face['y2'])
            area = (x2 - x1) * (y2 - y1)
            if area > max_area:
                max_area = area
                largest_face = face
        return largest_face
    
    def get_bounding_box(self, landmarks):
        """
        从关键点提取出人脸框
        """
        x_min = int(min(landmarks[:, 0]))
        x_max = int(max(landmarks[:, 0]))
        y_min = int(min(landmarks[:, 1]))
        y_max = int(max(landmarks[:, 1]))
        return (x_min, y_min, x_max, y_max)
    
    def find_largest_landmarks(self, all_landmarks):
        """
        找出面积最大的人脸关键点
        """
        if len(all_landmarks) > 1:
            max_area = 0
            largest_landmarks = None
            for landmarks in all_landmarks:
                x1, y1, x2, y2 = self.get_bounding_box(landmarks)
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    largest_landmarks = landmarks
            return largest_landmarks
        else:
            return all_landmarks[0]
        
    def compute_iou(self, box1, box2):
        # 计算两个矩形框的交并比（IoU）
        x1_min, y1_min, x1_max, y1_max = (box1['x1'],box1['y1'],box1['x2'],box1['y2'])
        x2_min, y2_min, x2_max, y2_max = (box2['x1'],box2['y1'],box2['x2'],box2['y2'])

        # 计算交集区域
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)

        inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)

        # 计算每个矩形框的面积
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)

        # 计算并集面积
        union_area = box1_area + box2_area - inter_area

        # 计算IoU
        iou = inter_area / union_area if union_area > 0 else 0
        return iou
    
    def dis(self,p1,p2):
        """
        计算两点距离
        """
        ans=0
        for i in range(p1.shape[0]):
            ans+=(p1[i]-p2[i])**2
        return sqrt(ans)

    def dotproduct(self,p1,p2):
        """
        计算两个向量的点乘
        """
        ans=0
        for i in range(p1.shape[0]):
            ans+=p1[i]*p2[i]
        return ans

    def face_rotate_angle(self,landmarks):
        """
        通过关键点，计算左右眼角连线与水平线的夹角
        """
        if self.dis(landmarks[8],landmarks[27]) == 0:
            return 0
        angle=acos(self.dotproduct(landmarks[8]-landmarks[27],np.array([0,1]))/self.dis(landmarks[8],landmarks[27]))
        if (landmarks[8]-landmarks[27])[0]>0:
            angle=2.0*pi-angle
        return angle/pi*180
    
    def rotate_image(self, image, center, angle):
        """
        旋转图像
        """
        # 计算旋转矩阵
        M = cv2.getRotationMatrix2D(center, angle, 1.0)

        # 旋转图像
        image = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))

        return image
    
    def rotate_points(self, original_points, center, angle):
        """
        使用旋转矩阵计算一组点旋转后的坐标
        original_points: 原始点坐标数组，形状为 (N, 2)，其中N是点的数量，每个点为(x, y)
        center: 旋转中心
        angle: 旋转角度
        return: 旋转后的点坐标数组，形状为 (N, 2)
        """
        # 确保输入是numpy数组
        points = np.array(original_points, dtype=np.float32)
        
        # 获取点的数量
        n = points.shape[0]
        
        # 构造齐次坐标矩阵 (N, 3)，第三列全为1
        homogeneous_points = np.hstack([points, np.ones((n, 1))])
        
        # 矩阵乘法实现批量变换 (2,3) × (3,N) = (2,N)，然后转置为(N,2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_points = M @ homogeneous_points.T
        rotated_points = rotated_points.T
        
        return rotated_points
        
    def crop_image_with_black_fill(self, image, center, length):
        # 获取原图像的高度和宽度
        img_height, img_width = image.shape[:2]

        # 创建一个全黑的图像，尺寸为裁剪区域的大小
        cropped = np.zeros((length, length, 3), dtype=np.uint8)

        # 计算裁剪区域在原图像中的实际起始和结束位置
        half_length = length // 2
        x1 = center[0] - half_length
        y1 = center[1] - half_length
        x2 = x1 + length
        y2 = y1 + length
        start_x = max(0, x1)
        start_y = max(0, y1)
        end_x = min(x2, img_width)
        end_y = min(y2, img_height)

        # 计算裁剪区域在新图像中的对应位置
        new_start_x = start_x - x1
        new_start_y = start_y - y1
        new_end_x = new_start_x + (end_x - start_x)
        new_end_y = new_start_y + (end_y - start_y)

        # 将原图像中存在的部分复制到新图像中
        cropped[new_start_y:new_end_y, new_start_x:new_end_x] = image[start_y:end_y, start_x:end_x]

        return cropped
    
    def downsample_image(self, image, scale_factor=0.5):
        """使用 cv2.resize() 对图像进行降采样"""
        # 计算新尺寸
        width = int(image.shape[1] * scale_factor)
        height = int(image.shape[0] * scale_factor)
        new_size = (width, height)

        # 使用 INTER_AREA 插值进行降采样
        downsampled = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        return downsampled
    
    def draw_68_landmarks(self, image, landmarks, color=(0, 255, 0), radius=2, thickness=-1):
        """
        在图像上绘制68个人脸特征点
        
        参数:
            image: 原始图像 (numpy数组)
            landmarks: 68个人脸特征点，形状为(68, 2)的numpy数组或列表，每个点为(x, y)坐标
            color: 点的颜色，默认为绿色(0, 255, 0)
            radius: 点的半径，默认为2
            thickness: 绘制厚度，-1表示填充，默认为-1
        
        返回:
            绘制了特征点的图像
        """
        # 复制原始图像，避免修改原图
        img_copy = image.copy()
        
        # 确保landmarks是numpy数组
        landmarks = np.array(landmarks, dtype=np.int32)
        
        # 逐个绘制特征点
        for (x, y) in landmarks:
            # 确保坐标在图像范围内
            if 0 <= x < img_copy.shape[1] and 0 <= y < img_copy.shape[0]:
                cv2.circle(img_copy, (x, y), radius, color, thickness)
        
        return img_copy
    
# 音频预处理模型
class Vocal_processor():
    def __init__(self, clip_path, attr_path):
        self.TARGET_SR = 32000
        self.audio_duration = 10
        self.segment_length = 1.0
        self.spectrogram_extractor = Spectrogram(n_fft=1024, hop_length=320, 
            win_length=1024, window='hann', center=True, pad_mode='reflect', 
            freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=self.TARGET_SR, n_fft=1024, 
            n_mels=64, fmin=50, fmax=14000, ref=1.0, amin=1e-10, top_db=None, 
            freeze_parameters=True)
        # 加载声音clip模型与文本属性
        self.clip, self.attr_features, self.attr_text = self.load_clip_attr(clip_path, attr_path)
        self.attr_type = {"0-7":torch.load(attr_type_checkpoints["vocal"]["0-7"]), "8+":torch.load(attr_type_checkpoints["vocal"]["8+"])}
        self.attr_range = {"0-7":torch.load(attr_range_checkpoints["vocal"]["0-7"], weights_only=False), "8+":torch.load(attr_range_checkpoints["vocal"]["8+"], weights_only=False)}

    
    def vocal2tensor(self, audio_np, sample_rate, age):
        clip_tensor = self.clip.get_audio_embeddings(audio_np, sample_rate)
        attr_sim = {}
        for key in self.attr_features:
            attr_sim[key] = self.clip.cos_sim(self.attr_features[key], clip_tensor)
        vocal_input = {"vocal_topk_attr": self.get_topk_attr(clip_tensor, age, topk=10),"vocal_attr_sim": attr_sim, "vocal": self.process_audio(audio_np, sample_rate).cuda()}
        return vocal_input
    
    def get_topk_attr(self, clip_tensor, age, topk=10):
        """
        计算疼痛/不痛文本与输入特征的相似度，返回topk个文本-相似度字典
        返回格式: {"pain": {text1: sim1, ...}, "painless": {text1: sim1, ...}}
        """
        age1_set = ["0", "1-3", "4-7"]
        age2_set = ["8+"]
        age = age[0]  # 取年龄分组
        
        # 1. 根据年龄分组，获取对应 疼痛/不痛 的文本特征张量 + 原始文本
        if age in age1_set:
            # 不痛
            painless_text_tensor = torch.stack(self.attr_type["0-7"]["painless"]["features"]).cuda()
            painless_text_list = self.attr_type["0-7"]["painless"]["text"]
            # 疼痛
            pain_text_tensor = torch.stack(self.attr_type["0-7"]["pain"]["features"]).cuda()
            pain_text_list = self.attr_type["0-7"]["pain"]["text"]
            
        elif age in age2_set:
            # 不痛
            painless_text_tensor = torch.stack(self.attr_type["8+"]["painless"]["features"]).cuda()
            painless_text_list = self.attr_type["8+"]["painless"]["text"]
            # 疼痛
            pain_text_tensor = torch.stack(self.attr_type["8+"]["pain"]["features"]).cuda()
            pain_text_list = self.attr_type["8+"]["pain"]["text"]
            
        else:
            # 未知年龄分组，返回空字典
            return {"pain": {}, "painless": {}}

        # 2. 计算余弦相似度
        painless_sim = self.clip.cos_sim(painless_text_tensor, clip_tensor)  # [N, 1]
        pain_sim = self.clip.cos_sim(pain_text_tensor, clip_tensor)

        # 3. 把相似度展平为一维
        painless_sim = painless_sim.squeeze().cpu().detach().numpy()  # 转为numpy数组
        pain_sim = pain_sim.squeeze().cpu().detach().numpy()

        # ---------------- 核心：最大最小值归一化 → 0~1 → ×10 → 0~10 ----------------
        def normalize_sim(text_list, sim_array, age):
            normalized = []
            for text, sim in zip(text_list, sim_array):
                min_val, max_val = self.attr_range[age][text]
                if max_val == min_val:
                    norm_val = 0.0
                else:
                    norm_val = (sim - min_val) / (max_val - min_val)
                
                # 强制限制 0~1，然后乘以 10 变成 0~10
                norm_val = np.clip(norm_val, 0.0, 1.0)
                norm_val = norm_val * 10  # 范围变为 0~10
                
                normalized.append(norm_val)
            return np.array(normalized)

        # 执行归一化（0~10 范围）
        if age in age1_set:
            painless_sim_norm = normalize_sim(painless_text_list, painless_sim, "0-7")
            pain_sim_norm = normalize_sim(pain_text_list, pain_sim, "0-7")
        elif age in age2_set:
            painless_sim_norm = normalize_sim(painless_text_list, painless_sim, "8+")
            pain_sim_norm = normalize_sim(pain_text_list, pain_sim, "8+")

        # ---------------- 工具函数：取TopK文本和相似度 ----------------
        def get_topk_dict(text_list, sim_array, k):
            """输入文本列表+相似度数组，返回按相似度降序的topk字典{text: sim}"""
            # 绑定文本和相似度
            text_sim_pairs = list(zip(text_list, sim_array))
            # 按相似度降序排序
            text_sim_pairs.sort(key=lambda x: x[1], reverse=True)
            # 取前k个，转字典
            topk_pairs = text_sim_pairs[:k]
            return {text: round(float(sim), 1) for text, sim in topk_pairs}

        # 4. 分别获取疼痛、不痛的TopK
        pain_topk = get_topk_dict(pain_text_list, pain_sim_norm, topk)
        painless_topk = get_topk_dict(painless_text_list, painless_sim_norm, topk)

        # 5. 按要求格式返回
        return {
            "pain": pain_topk,
            "painless": painless_topk
        }

    def video2vocal(self, video_path):
        video_clip = mped.VideoFileClip(video_path)
        # 关闭视频内存
        video_clip.reader.close()
        audio_clip = video_clip.audio
        if audio_clip is None:
            return None, None
        audio_np = audio_clip.to_soundarray(fps=audio_clip.fps)
        audio_np = audio_np.T.astype(np.float32)
        audio_tensor = torch.from_numpy(audio_np)
        
        return audio_tensor, audio_clip.fps
    
    def load_clip_attr(self, clip_path, attr_path):
        clip = CLAP(model_fp = clip_path, version = '2023', use_cuda=True)

        attr_features = {}
        attr_text = {}
        age_attr_dic = torch.load(attr_path)
        for key in age_attr_dic:
            attr_features[key] = torch.stack(age_attr_dic[key]["features"]).cuda()
            attr_text[key] = age_attr_dic[key]["text"]
        
        return clip, attr_features, attr_text
    
    def process_audio(self, audio_time_series, sample_rate):
        audio_tensors = []
        audio_time_series = audio_time_series[0]

        # 重采样到统一的采样率
        if sample_rate != self.TARGET_SR:
            resampler = T.Resample(
                orig_freq=sample_rate,
                new_freq=self.TARGET_SR,
                dtype=audio_time_series.dtype  # 保持数据类型一致
            )
            audio_time_series = resampler(audio_time_series)

        # 统一时间长度
        if self.audio_duration*self.TARGET_SR >= audio_time_series.shape[0]:
            repeat_factor = int(np.ceil((self.audio_duration*self.TARGET_SR) /
                                        audio_time_series.shape[0]))
            # Repeat audio_time_series by repeat_factor to match audio_duration
            audio_time_series = audio_time_series.repeat(repeat_factor)
            # remove excess part of audio_time_series
            audio_time_series = audio_time_series[0:self.audio_duration*self.TARGET_SR]
        else:
            # audio_time_series is longer than predefined audio duration,
            # so audio_time_series is trimmed
            audio_time_series = audio_time_series[:self.audio_duration*self.TARGET_SR]

        audio_tensors.append(torch.FloatTensor(audio_time_series))
        audio_tensors = torch.stack(audio_tensors)

        processed_audio_tensors = self.spectrogram_extractor(audio_tensors)
        processed_audio_tensors = self.logmel_extractor(processed_audio_tensors)

        return processed_audio_tensors
    
if __name__ == "__main__":
    dp = Data_processor()
    video_path = "your_video_path/video.mp4"
    input = dp.video2input(video_path, "0")