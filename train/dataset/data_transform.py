import random
import torch
from torchvision import transforms
import torchvision.transforms.functional as F

class ConsistentCompose:
    def __init__(self, transforms):
        self.transforms = transforms
        
    def __call__(self, img_sequence):
        # 确保输入是序列
        if not isinstance(img_sequence, list):
            img_sequence = [img_sequence]
        
        # 保存随机状态和参数
        state = random.getstate()
        color_jitter_params = None
        hflip_applied = None
        
        # 处理序列中的每个图像
        output_sequence = []
        for i, img in enumerate(img_sequence):
            # 对第一个图像，记录随机参数
            if i == 0:
                # 保存随机状态
                random.setstate(state)
                
                # 应用水平翻转并记录是否应用
                hflip_applied = False
                for t in self.transforms:
                    if isinstance(t, transforms.RandomHorizontalFlip):
                        if random.random() < t.p:
                            img = F.hflip(img)
                            hflip_applied = True
                        break
                
                # 应用颜色抖动并记录参数
                color_jitter_params = None
                for t in self.transforms:
                    if isinstance(t, transforms.ColorJitter):
                        # 生成亮度、对比度、饱和度和色调的随机调整参数
                        brightness = t.brightness
                        brightness_factor = random.uniform(max(0, 1 - brightness[0]), 1 + brightness[1])
                        
                        contrast = t.contrast
                        contrast_factor = random.uniform(max(0, 1 - contrast[0]), 1 + contrast[1])
                        
                        saturation = t.saturation
                        saturation_factor = random.uniform(max(0, 1 - saturation[0]), 1 + saturation[1])
                        
                        hue = t.hue
                        hue_factor = random.uniform(-hue[0], hue[1])
                        
                        # 保存参数
                        color_jitter_params = {
                            'brightness_factor': brightness_factor,
                            'contrast_factor': contrast_factor,
                            'saturation_factor': saturation_factor,
                            'hue_factor': hue_factor
                        }
                        
                        # 应用颜色变换
                        img = F.adjust_brightness(img, brightness_factor)
                        img = F.adjust_contrast(img, contrast_factor)
                        img = F.adjust_saturation(img, saturation_factor)
                        img = F.adjust_hue(img, hue_factor)
                        break
                
                # 应用其他确定性变换
                for t in self.transforms:
                    if not isinstance(t, (transforms.RandomHorizontalFlip, transforms.ColorJitter)):
                        img = t(img)
                output_sequence.append(img)
            
            # 对后续图像，使用相同的随机参数
            else:
                # 应用相同的水平翻转
                if hflip_applied:
                    img = F.hflip(img)
                
                # 应用相同的颜色抖动
                if color_jitter_params is not None:
                    img = F.adjust_brightness(img, color_jitter_params['brightness_factor'])
                    img = F.adjust_contrast(img, color_jitter_params['contrast_factor'])
                    img = F.adjust_saturation(img, color_jitter_params['saturation_factor'])
                    img = F.adjust_hue(img, color_jitter_params['hue_factor'])
                
                # 应用其他确定性变换
                for t in self.transforms:
                    if not isinstance(t, (transforms.RandomHorizontalFlip, transforms.ColorJitter)):
                        img = t(img)
                output_sequence.append(img)
        
        return output_sequence

class VocalNormalize:
    def __init__(self, input_min=-80, input_max=0):
        self.input_min = input_min
        self.input_max = input_max
        self.scale = input_max - input_min
        
    def __call__(self, x):
        # 确保输入在有效范围内
        x = torch.clamp(x, self.input_min, self.input_max)
        # 线性映射到 [0,1]
        return (x - self.input_min) / self.scale