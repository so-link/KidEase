from retinaface import RetinaFace
import cv2
import os
import face_alignment
import sys
import numpy as np
from math import acos,pi,sqrt
import torch



# 视频预处理工具类
class video_process:
    def __init__(self, cuda_id):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{cuda_id}"
        # 加载人脸识别模型和人脸关键点识别模型
        self.face_detector = RetinaFace()
        self.point_detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.THREE_D, flip_input=False,device="cuda")

    def mp42face(self, video_path, save_path, second=1, info=None, frame_save_path=None):
        """
        函数功能：从视频中提取人脸
        video_path：视频路径
        save_path：保存路径，为文件夹
        second：视频截取间隔，默认为1秒1张人脸
        info：与人脸图片的文件命名有关的信息，如疼痛标签
        frame_save_path：如果要保存整张帧，则填写
        返回总帧数和可用帧数，以便评估质量
        """

        # 创建保存的文件夹
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        if frame_save_path is not None:
            if not os.path.exists(frame_save_path):
                os.makedirs(frame_save_path)

        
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

        # # 清除显存缓存
        # torch.cuda.empty_cache()
        try:
            # 读取视频帧
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % step == 0:
                    if frame_save_path is not None:
                        if info is not None:
                            cv2.imwrite(os.path.join(frame_save_path, f"{info['video_id']}_v{info['video_version']}_s{second_count}_p{info['label']}_f{info['face']}_l{info['leg']}_a{info['body']}_c{info['cry']}_com{info['comfort']}.jpg"), frame)
                        else:
                            cv2.imwrite(os.path.join(frame_save_path, f"{second_count}.jpg"), frame)
                    # cv2打开为BGR格式，需要转成RGB格式
                    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # 识别人脸并选出最大那张
                    face_boxes = self.face_detector.predict(image_rgb, 0.7)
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
                                frame = self.rotate_image(frame, center, angle)

                            # 截取人脸并保存
                            face = self.crop_image_with_black_fill(frame, center, length)
                            if info is not None:
                                cv2.imwrite(os.path.join(save_path, f"{info['video_id']}_v{info['video_version']}_s{second_count}_p{info['label']}_f{info['face']}_l{info['leg']}_a{info['body']}_c{info['cry']}_com{info['comfort']}.jpg"), face)
                            else:
                                cv2.imwrite(os.path.join(save_path, f"{second_count}.jpg"), face)
                            available_num += 1
                    #     else:
                    #         cv2.imwrite(os.path.join(save_path, f"{count}iou.jpg"), frame)
                    # else:
                    #     cv2.imwrite(os.path.join(save_path, f"{count}noface.jpg"), frame)
                        
                    second_count += second
                    all_num += 1

                frame_count += 1
            cap.release()
        except Exception as e:
            print(e)
            print(f"{video_path}出错")
            return 0, 0
        
        return all_num, available_num
    
    def mp42mouth(self, video_path, save_path, second=1, info=None, frame_save_path=None):
        """
        函数功能：从视频中提取嘴巴
        video_path：视频路径
        save_path：保存路径，为文件夹
        second：视频截取间隔，默认为1秒1张
        info：与嘴巴图片的文件命名有关的信息，如疼痛标签
        frame_save_path：如果要保存整张帧，则填写
        返回总帧数和可用帧数，以便评估质量
        """

        # 创建保存的文件夹
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        if frame_save_path is not None:
            if not os.path.exists(frame_save_path):
                os.makedirs(frame_save_path)

        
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

        # # 清除显存缓存
        # torch.cuda.empty_cache()
        try:
            # 读取视频帧
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % step == 0:
                    if frame_save_path is not None:
                        if info is not None:
                            cv2.imwrite(os.path.join(frame_save_path, f"{info['video_id']}_v{info['video_version']}_s{second_count}_p{info['label']}_f{info['face']}_l{info['leg']}_a{info['body']}_c{info['cry']}_com{info['comfort']}.jpg"), frame)
                        else:
                            cv2.imwrite(os.path.join(frame_save_path, f"{second_count}.jpg"), frame)
                    # cv2打开为BGR格式，需要转成RGB格式
                    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # 识别人脸并选出最大那张
                    face_boxes = self.face_detector.predict(image_rgb, 0.7)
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
                            scale = 1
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
                                # 嘴巴的坐标48~67,加上坐标偏移，对应上frame上的嘴巴坐标
                                mouth_landmarks = np.round(landmarks[48:,:]/scale).astype(int) + np.array([x1, y1])
                            
                                # 旋转图像
                                if angle != 0:
                                    frame = self.rotate_image(frame, center, angle)
                                    mouth_landmarks = self.rotate_points(mouth_landmarks, center, angle)
                                # 截取嘴巴并保存
                                mouth_x1 = max(0, int(np.min(mouth_landmarks[:,0])))
                                mouth_y1 = max(0, int(np.min(mouth_landmarks[:,1])))
                                mouth_x2 = min(width, int(np.max(mouth_landmarks[:,0])))
                                mouth_y2 = min(height, int(np.max(mouth_landmarks[:,1])))
                                mouth_center = ((mouth_x2+mouth_x1) // 2, (mouth_y2+mouth_y1) // 2)
                                mouth_length = max((mouth_x2 - mouth_x1), (mouth_y2-mouth_y1))
                                mouth  = self.crop_image_with_black_fill(frame, mouth_center, mouth_length)
                                if info is not None:
                                    cv2.imwrite(os.path.join(save_path, f"{info['video_id']}_v{info['video_version']}_s{second_count}_p{info['label']}_f{info['face']}_l{info['leg']}_a{info['body']}_c{info['cry']}_com{info['comfort']}.jpg"), mouth)
                                else:
                                    cv2.imwrite(os.path.join(save_path, f"{second_count}.jpg"), mouth)
                                available_num += 1
                    #     else:
                    #         cv2.imwrite(os.path.join(save_path, f"{count}iou.jpg"), frame)
                    # else:
                    #     cv2.imwrite(os.path.join(save_path, f"{count}noface.jpg"), frame)
                        
                    second_count += second
                    all_num += 1

                frame_count += 1
            cap.release()
        except Exception as e:
            print(e)
            print(f"{video_path}出错")
            return 0, 0
        
        return all_num, available_num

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

        
if __name__ == "__main__":
    vp = video_process(4)
    video_path = "your_video_path/video.mp4"
    save_path = "your_save_path"
    a, b = vp.mp42mouth(video_path, save_path, second = 1)
    print(a, b)
    
            
