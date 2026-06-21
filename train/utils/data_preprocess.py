import tensorflow as tf
# # 获取所有CPU设备
# cpu_devices = tf.config.list_physical_devices('CPU')
# # 仅保留CPU设备（禁用GPU）
# tf.config.set_visible_devices(cpu_devices, 'CPU')

import pandas as pd
import os
import re
from video_process import video_process
import multiprocessing as mp
from tqdm import tqdm
import time
import csv
import moviepy.editor as mped
from wav_process import separate_vocal, wav2npy, wav2npy_Tool


        
def get_workset(csv_path):
    """
    将csv转成字典格式的数据，便于后续处理
    csv_path: csv数据路径
    """
    df = pd.read_csv(csv_path)
    # 定义区间和对应的分类标签
    bins = [0, 1, 4, 8, float('inf')]  # 分组的边界
    labels = ['0', '1-3', '4-7', '8+']  # 每个区间的标签
    df['年龄分类'] = pd.cut(df['年龄'], bins=bins, labels=labels, right=False)
    # pd.set_option('display.max_rows', None)
    age_pain_df = {}
    for label in labels:
        age_df = df[df['年龄分类']==label]
        pain_df = {}
        for i in range(1,11):
            if i != 10:
                pain_df[i] = age_df[(age_df['avg(FLACC)'] >= i-1)&(age_df['avg(FLACC)'] < i)]
            else:
                pain_df[i] = age_df[age_df['avg(FLACC)'] >= i-1]
        age_pain_df[label] = pain_df
    
    video_path1 = 'your_save_path/Pain_data/mp4/Android'
    video_path2 = 'your_save_path/Pain_data/mp4'

    wav_path1 = 'your_save_path/Pain_data/wav/Android'
    wav_path2 = 'your_save_path/Pain_data/wav'

    work_set = []
    
    # 正则表达式匹配
    pattern1 = r'(\d+)-(\d+)_'
    pattern2 = r'(\d+)-[^-]*-(\d+)'
    pattern3 = r'(\d+)-(\d+).'

    for age in age_pain_df:
        for pain in age_pain_df[age]:
            pain_df = age_pain_df[age][pain]
            for index, row in pain_df.iterrows():
                video = row["视频"]

                match = re.match(pattern1, video)
                if match is None:
                    match = re.match(pattern2, video)
                    if match is None:
                        match = re.match(pattern3, video)
                        if match is None:
                            print(f'video:{video} not match')
                            continue

                if not match is None:
                    video_id = match.group(1)
                    video_version = match.group(2) 


                video_path = os.path.join(video_path1,video)
                if not os.path.exists(video_path):
                    video_path = os.path.join(video_path2,video)
                if not os.path.exists(video_path):
                    print(f"{video} not found")
                    continue

                wav_path = os.path.join(wav_path1,f"{video.split('.')[0]}.wav")
                if not os.path.exists(wav_path):
                    wav_path = os.path.join(wav_path2,f"{video.split('.')[0]}.wav")
                if not os.path.exists(video_path):
                    wav_path = None


                work_set.append({"video_path":video_path, 
                                 "wav_path":wav_path,
                                 "age":row["年龄分类"], 
                                 "video_id":video_id, 
                                 "video_version":str(int(video_version)), 
                                 "label":round(row["avg(FLACC)"],2),
                                 "face":round(row["avg(面部表情)"],2),
                                 "leg":round(row["avg(腿部活动)"],2),
                                 "body":round(row["avg(体位)"],2),
                                 "cry":round(row["avg(哭闹)"],2),
                                 "comfort":round(row["avg(可安慰度)"],2),})

    return work_set

def video_list2face(work_num, shared_counter, lock, queue, workset, cuda_id, save_path, save_frame=False):
    """
    函数功能：多个视频转人脸
    work_num：进程编号
    shared_counter：共享计数器，统计多进程的总完成数
    lock：共享资源锁，对计数器进行管理
    queue：传递子进程的信息队列
    workset：处理的视频集合
    cuda_id：子进程运行的cuda位置
    save_path：处理后的数据保存路径
    save_frame：是否保存视频帧
    """
    vp = video_process(cuda_id)
    for item in workset:
        pain_score = item["label"]

        if pain_score < 0:
            pain_score = 0
        elif pain_score > 10:
            pain_score = 10

        if pain_score == 10:
            pain_level = 10
        else:
            pain_level = int(pain_score+1)

        face_save_path = os.path.join(save_path, "face", item["age"], str(pain_level))
        if save_frame:
            frame_save_path = os.path.join(save_path, "frame", item["age"], str(pain_level))
        else:
            frame_save_path = None

        all_num, available_num = vp.mp42face(item["video_path"], face_save_path, info=item, frame_save_path=frame_save_path)

        with lock:
            shared_counter.value += 1
            queue.put((work_num, item["video_path"], all_num, available_num))

def video_list2mouth(work_num, shared_counter, lock, queue, workset, cuda_id, save_path):
    """
    函数功能：多个视频转嘴巴
    work_num：进程编号
    shared_counter：共享计数器，统计多进程的总完成数
    lock：共享资源锁，对计数器进行管理
    queue：传递子进程的信息队列
    workset：处理的视频集合
    cuda_id：子进程运行的cuda位置
    save_path：处理后的数据保存路径
    """
    vp = video_process(cuda_id)
    for item in workset:
        pain_score = item["label"]

        if pain_score < 0:
            pain_score = 0
        elif pain_score > 10:
            pain_score = 10

        if pain_score == 10:
            pain_level = 10
        else:
            pain_level = int(pain_score+1)

        mouth_save_path = os.path.join(save_path, "mouth", item["age"], str(pain_level))

        all_num, available_num = vp.mp42mouth(item["video_path"], mouth_save_path, info=item)

        with lock:
            shared_counter.value += 1
            queue.put((work_num, item["video_path"], all_num, available_num))

def mp_face(workset, process_num, cuda_visible, save_path, save_frame=False):
    """
    函数功能：多进程处理视频转人脸
    workset：处理的视频集合
    process_num：进程数
    cuda_visible：cuda可用组，将进程均匀分配到各cuda上运行
    save_path：处理后的数据保存路径
    save_frame：是否保存视频帧
    """

    # 初始化多进程参数
    mplist = []
    total_num = len(workset)
    work_num = int(total_num/process_num)

    # 使用 Manager 来创建共享变量和锁
    manager = mp.Manager()
    shared_counter = manager.Value('i', 0)  # 共享的计数器，初始值为0
    lock = manager.Lock()  # 用于避免进程之间的竞争条件
    queue = mp.Queue()  # 队列，用于传递任务编号

    # 记录各视频的截取人脸质量
    quality_csv = os.path.join(save_path, "quality.csv")

    with open(quality_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['视频名称', '总提取帧数', '人脸帧数'])  # 表头

        for i in range(process_num):
            start = i*work_num
            end = start + work_num
            cuda_id = i%len(cuda_visible)
            if i != process_num - 1:
                p = mp.Process(target=video_list2face,args=(i,shared_counter,lock,queue,workset[start:end],cuda_visible[cuda_id],save_path, save_frame))
            else:
                p = mp.Process(target=video_list2face,args=(i,shared_counter,lock,queue,workset[start:],cuda_visible[cuda_id],save_path, save_frame))
            mplist.append(p)
            p.start()

        # 使用 tqdm 显示进度条，主进程监控共享计数器
        with tqdm(total=total_num) as pbar:
            while shared_counter.value < total_num:
                if not queue.empty():
                    work_num, video_path, all_num, available_num = queue.get()  # 获取任务和子任务的编号以及其他参数
                    video_name = video_path.split("/")[-1]
                    writer.writerow([video_name, all_num, available_num])
                    pbar.update(1)  # 更新进度条
                    pbar.set_postfix({'work_num': work_num, 'video_done': video_path})  # 在进度条中显示子任务编号以及其他参数
                    pbar.n = shared_counter.value  # 更新进度条的当前值
                    pbar.refresh()  # 刷新进度条显示

                time.sleep(0.1)  # 每隔一小段时间检查一次

        # 等待所有子线程结束            
        for p in mplist:
            p.join()

def mp_mouth(workset, process_num, cuda_visible, save_path):
    """
    函数功能：多进程处理视频转嘴巴
    workset：处理的视频集合
    process_num：进程数
    cuda_visible：cuda可用组，将进程均匀分配到各cuda上运行
    save_path：处理后的数据保存路径
    """

    # 初始化多进程参数
    mplist = []
    total_num = len(workset)
    work_num = int(total_num/process_num)

    # 使用 Manager 来创建共享变量和锁
    manager = mp.Manager()
    shared_counter = manager.Value('i', 0)  # 共享的计数器，初始值为0
    lock = manager.Lock()  # 用于避免进程之间的竞争条件
    queue = mp.Queue()  # 队列，用于传递任务编号

    # 记录各视频的截取嘴巴质量
    quality_csv = os.path.join(save_path, "mouth_quality.csv")

    with open(quality_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['视频名称', '总提取帧数', '嘴巴帧数'])  # 表头

        for i in range(process_num):
            start = i*work_num
            end = start + work_num
            cuda_id = i%len(cuda_visible)
            if i != process_num - 1:
                p = mp.Process(target=video_list2mouth,args=(i,shared_counter,lock,queue,workset[start:end],cuda_visible[cuda_id],save_path))
            else:
                p = mp.Process(target=video_list2mouth,args=(i,shared_counter,lock,queue,workset[start:],cuda_visible[cuda_id],save_path))
            mplist.append(p)
            p.start()

        # 使用 tqdm 显示进度条，主进程监控共享计数器
        with tqdm(total=total_num) as pbar:
            while shared_counter.value < total_num:
                if not queue.empty():
                    work_num, video_path, all_num, available_num = queue.get()  # 获取任务和子任务的编号以及其他参数
                    video_name = video_path.split("/")[-1]
                    writer.writerow([video_name, all_num, available_num])
                    pbar.update(1)  # 更新进度条
                    pbar.set_postfix({'work_num': work_num, 'video_done': video_path})  # 在进度条中显示子任务编号以及其他参数
                    pbar.n = shared_counter.value  # 更新进度条的当前值
                    pbar.refresh()  # 刷新进度条显示

                time.sleep(0.1)  # 每隔一小段时间检查一次

        # 等待所有子线程结束            
        for p in mplist:
            p.join()

def get_mp4_files(folder_path):
    """
    获取该路径下的所有MP4的路径，返回所有的MP4路径集合
    """
    mp4_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith('.mp4'):
                mp4_files.append(os.path.join(root, file))
    return mp4_files

def get_wav_files(folder_path):
    """
    获取该路径下的所有wav的路径，返回所有的wav路径集合
    """
    wav_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith('.wav'):
                wav_files.append(os.path.join(root, file))
    return wav_files

def video_list2wav(shared_counter, lock, videoset, save_path):
    """
    函数功能：多个视频转wav文件
    shared_counter：共享计数器，统计多进程的总完成数
    lock：共享资源锁，对计数器进行管理
    videoset：多个视频路径集合
    save_path：wav保存路径
    """
    pattern = r'/([^/]+)\.mp4$'
    for video_path in videoset:
        match = re.search(pattern, video_path)
        if match:
            if "Android" in video_path:
                wav_save_path = os.path.join(save_path, "Android", f"{match.group(1)}.wav")
            else:
                wav_save_path = os.path.join(save_path, f"{match.group(1)}.wav")

            my_clip = mped.VideoFileClip(video_path)
            my_clip.audio.write_audiofile(wav_save_path)

            with lock:
                shared_counter.value += 1
        else:
            print(f"{video_path}未能匹配")

def mp_wav(videoset, process_num, save_path):
    """
    函数功能：多进程处理视频转wav
    videoset：处理的视频路径集合
    process_num：进程数
    save_path：wav保存路径
    """
    mplist = []
    total_num = len(videoset)
    work_num = int(total_num/process_num)

    # 使用 Manager 来创建共享变量和锁
    manager = mp.Manager()
    shared_counter = manager.Value('i', 0)  # 共享的计数器，初始值为0
    lock = manager.Lock()  # 用于避免进程之间的竞争条件

    for i in range(process_num):
        start = i*work_num
        end = start + work_num
        if i != process_num - 1:
            p = mp.Process(target=video_list2wav,args=(shared_counter,lock,videoset[start:end],save_path))
        else:
            p = mp.Process(target=video_list2wav,args=(shared_counter,lock,videoset[start:],save_path))
        mplist.append(p)
        p.start()

    # 使用 tqdm 显示进度条，主进程监控共享计数器
    with tqdm(total=total_num,delay=3) as pbar:
        while shared_counter.value < total_num:
            pbar.n = shared_counter.value  # 更新进度条的当前值
            pbar.refresh()  # 刷新进度条显示
            
    for p in mplist:
        p.join()

def wav_list2vocal(shared_counter, lock, wavset, save_path):
    """
    函数功能：多个wav提取人声wav文件
    shared_counter：共享计数器，统计多进程的总完成数
    lock：共享资源锁，对计数器进行管理
    wavset：多个wav路径集合
    save_path：人声wav保存路径
    """
    sv = separate_vocal()
    for wav_path in wavset:
        if "Android" in wav_path:
            wav_save_path = os.path.join(save_path, "Android")
        else:
            wav_save_path = save_path
        sv.wav2vocal(wav_path, wav_save_path)
        with lock:
            shared_counter.value += 1

def mp_vocal(wavset, process_num, save_path):
    """
    函数功能：多进程处理wav转voacl
    wavset：处理的wav路径集合
    process_num：进程数
    save_path：vocal保存路径
    """
    mplist = []
    total_num = len(wavset)
    work_num = int(total_num/process_num)

    # 使用 Manager 来创建共享变量和锁
    manager = mp.Manager()
    shared_counter = manager.Value('i', 0)  # 共享的计数器，初始值为0
    lock = manager.Lock()  # 用于避免进程之间的竞争条件

    for i in range(process_num):
        start = i*work_num
        end = start + work_num
        if i != process_num - 1:
            p = mp.Process(target=wav_list2vocal,args=(shared_counter,lock,wavset[start:end],save_path))
        else:
            p = mp.Process(target=wav_list2vocal,args=(shared_counter,lock,wavset[start:],save_path))
        mplist.append(p)
        p.start()

    # 使用 tqdm 显示进度条，主进程监控共享计数器
    with tqdm(total=total_num,delay=3) as pbar:
        while shared_counter.value < total_num:
            pbar.n = shared_counter.value  # 更新进度条的当前值
            pbar.refresh()  # 刷新进度条显示
            
    for p in mplist:
        p.join()

def vocal_list2npy(shared_counter, lock, workset, save_path):
    """
    函数功能：多个vocal转梅尔频谱图npy
    work_num：进程编号
    shared_counter：共享计数器，统计多进程的总完成数
    lock：共享资源锁，对计数器进行管理
    workset：处理的视频集合
    save_path：处理后的数据保存路径
    """
    wav_tool = wav2npy_Tool()
    for item in workset:
        pain_score = item["label"]

        if pain_score < 0:
            pain_score = 0
        elif pain_score > 10:
            pain_score = 10

        if pain_score == 10:
            pain_level = 10
        else:
            pain_level = int(pain_score+1)

        npy_save_path = os.path.join(save_path, "raw_wav_new", item["age"], str(pain_level))
        # wav2npy(item["wav_path"], npy_save_path, info=item)
        wav_tool.wav2npy(item["wav_path"], npy_save_path, info=item)

        with lock:
            shared_counter.value += 1

def mp_npy(workset, process_num, save_path):
    """
    函数功能：多进程处理vocal转梅尔频谱图npy
    workset：处理的视频集合
    process_num：进程数
    save_path：处理后的数据保存路径
    """

    # 初始化多进程参数
    mplist = []
    total_num = len(workset)
    work_num = int(total_num/process_num)

    # 使用 Manager 来创建共享变量和锁
    manager = mp.Manager()
    shared_counter = manager.Value('i', 0)  # 共享的计数器，初始值为0
    lock = manager.Lock()  # 用于避免进程之间的竞争条件

    for i in range(process_num):
        start = i*work_num
        end = start + work_num
        if i != process_num - 1:
            p = mp.Process(target=vocal_list2npy,args=(shared_counter,lock,workset[start:end],save_path))
        else:
            p = mp.Process(target=vocal_list2npy,args=(shared_counter,lock,workset[start:],save_path))
        mplist.append(p)
        p.start()

    # 使用 tqdm 显示进度条，主进程监控共享计数器
    with tqdm(total=total_num,delay=3) as pbar:
        while shared_counter.value < total_num:
            pbar.n = shared_counter.value  # 更新进度条的当前值
            pbar.refresh()  # 刷新进度条显示

    # 等待所有子线程结束            
    for p in mplist:
        p.join()

if __name__ == "__main__":
    # process_num = 8
    # cuda_visible = [4,5]
    # save_path = "/Pain_processed"
    # citys = ["广州", "北京", "上海", "河南", "西安", "湖南", "重庆", "安徽", "浙江"]
    # for city in citys:
    #     ws = get_workset(f"/Pain_processed/score_csv/{city}.csv")
    #     city_save_path = os.path.join(save_path, city)
    #     if not os.path.exists(city_save_path):
    #         os.mkdir(city_save_path)
    #     print(f"{city}视频裁剪任务开始")
    #     mp_face(ws, process_num, cuda_visible, city_save_path, save_frame=True)
    #     print(f"{city}视频裁剪任务已完成")

    # process_num = 4
    # cuda_visible = ['4']
    # save_path = "/Pain_processed"
    # citys = ["广州", "北京", "上海", "河南", "西安", "湖南", "重庆", "安徽", "浙江"]
    # for city in citys:
    #     ws = get_workset(f"/Pain_processed/score_csv/{city}.csv")
    #     city_save_path = os.path.join(save_path, city)
    #     if not os.path.exists(city_save_path):
    #         os.mkdir(city_save_path)
    #     print(f"{city}视频裁剪任务开始")
    #     mp_mouth(ws, process_num, cuda_visible, city_save_path)
    #     print(f"{city}视频裁剪任务已完成")

    # data_path = "/Pain_data/mp4"
    # save_path = "/Pain_data/wav"
    # process_num = 8
    # videoset = get_mp4_files(data_path)
    # mp_wav(videoset, process_num, save_path)
    # print("视频转wav任务已完成")

    # data_path = "/Pain_data/wav"
    # save_path = "/Pain_data/vocal_wav"
    # process_num = 8
    # wavset = get_wav_files(data_path)
    # mp_vocal(wavset, process_num, save_path)
    # print("wav转vocal任务已完成")

    data_path = "/Pain_data/wav"
    save_path = "/Pain_processed"
    process_num = 8
    citys = ["广州", "北京", "上海", "河南", "西安", "湖南", "重庆", "安徽", "浙江"]
    for city in citys:
        ws = get_workset(f"/Pain_processed/score_csv/{city}.csv")
        city_save_path = os.path.join(save_path, city)
        if not os.path.exists(city_save_path):
            os.mkdir(city_save_path)
        print(f"{city}vocal转npy任务开始")
        mp_npy(ws, process_num, city_save_path)
        print(f"{city}vocal转npy已完成")
