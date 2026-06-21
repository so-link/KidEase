import json
import math
import os
from pathlib import Path
import random
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fft import fft, fftfreq
import argparse
from spleeter.separator import Separator
from spleeter.audio.adapter import AudioAdapter
import librosa
import librosa.display
import torch
import torchaudio
from torchlibrosa.stft import Spectrogram, LogmelFilterBank
import torchaudio.transforms as T
from tqdm import tqdm

# 设置中文显示
plt.rcParams["font.family"] = ["AR PL UKai CN"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

random.seed(30)

def plot_waveform(signal, sample_rate, duration, title="波形图"):
    """绘制音频波形图"""
    time = np.linspace(0, duration, len(signal))
    
    plt.figure(figsize=(10, 4))
    plt.plot(time, signal)
    plt.title(title)
    plt.xlabel("时间 (秒)")
    plt.ylabel("振幅")
    plt.grid(True)
    plt.tight_layout()
    
    return plt

def plot_spectrum(signal, sample_rate, title="频谱图"):
    """绘制音频频谱图"""
    n = len(signal)
    yf = fft(signal)
    xf = fftfreq(n, 1 / sample_rate)[:n//2]
    yf_abs = 2.0/n * np.abs(yf[:n//2])
    
    plt.figure(figsize=(10, 4))
    plt.plot(xf, yf_abs)
    plt.title(title)
    plt.xlabel("频率 (Hz)")
    plt.ylabel("幅度")
    plt.grid(True)
    plt.tight_layout()
    
    return plt

def plot_spectrogram(signal, sample_rate, title="语谱图"):
    """绘制音频语谱图"""
    plt.figure(figsize=(10, 4))
    plt.specgram(signal, Fs=sample_rate, NFFT=1024, noverlap=512, cmap='viridis')
    plt.colorbar(label='强度 (dB)')
    plt.title(title)
    plt.xlabel("时间 (秒)")
    plt.ylabel("频率 (Hz)")
    plt.tight_layout()
    
    return plt

def draw_wav(input_file, output_dir=None, plot_type='all'):
    """读取WAV文件并绘制频谱图"""
    if output_dir:
        if not os.path.exists(output_dir):
            os.mkdir(output_dir)
    try:
        # 读取WAV文件
        sample_rate, signal = wavfile.read(input_file)
        
        # 处理多声道音频（取第一个声道）
        if len(signal.shape) > 1:
            signal = signal[:, 0]
            
        # 计算音频时长
        duration = len(signal) / sample_rate
        
        # 创建输出目录
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # 绘制指定类型的图
        if plot_type in ['waveform', 'all']:
            plt_wave = plot_waveform(signal, sample_rate, duration, 
                                     f"{os.path.basename(input_file)} - 波形图")
            if output_dir:
                plt_wave.savefig(os.path.join(output_dir, "waveform.png"))
            else:
                plt_wave.show()
        
        if plot_type in ['spectrum', 'all']:
            plt_spec = plot_spectrum(signal, sample_rate, 
                                    f"{os.path.basename(input_file)} - 频谱图")
            if output_dir:
                plt_spec.savefig(os.path.join(output_dir, "spectrum.png"))
            else:
                plt_spec.show()
        
        if plot_type in ['spectrogram', 'all']:
            plt_spectro = plot_spectrogram(signal, sample_rate, 
                                          f"{os.path.basename(input_file)} - 语谱图")
            if output_dir:
                plt_spectro.savefig(os.path.join(output_dir, "spectrogram.png"))
            else:
                plt_spectro.show()
        
        print(f"频谱图{'已保存到 ' + output_dir if output_dir else '已显示'}")
        
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")
        raise

# 分离人声工具
class separate_vocal:
    def __init__(self):
        # 初始化音频适配器
        self.audio_loader = AudioAdapter.default()
        # 初始化分离模型（2stems = 人声 + 伴奏）
        self.separator = Separator('spleeter:2stems', multiprocess=False)

    def wav2vocal(self, wav_path, save_path, sample_rate=44100):
        # 加载音频文件
        waveform, _ = self.audio_loader.load(wav_path, sample_rate=sample_rate)
        # 执行分离
        prediction = self.separator.separate(waveform)
        # 保存人声
        audio_path = os.path.join(save_path, f"{os.path.splitext(os.path.basename(wav_path))[0]}.wav")
        self.audio_loader.save(audio_path, prediction["vocals"], sample_rate)

def wav2npy(wav_path, save_path, info=None, segment_length=1.0, n_mels=128, n_fft=2048, hop_length=512):
    """
    将WAV文件转换为梅尔频谱图并保存为NPY文件
    
    参数:
        wav_path (str): 输入WAV文件路径
        save_path (str): 保存目录
        info: 与频谱图文件命名有关的信息，如疼痛标签
        segment_length (float, optional): 音频分段长度（秒），默认为1.0秒
        n_mels (int, optional): 梅尔滤波器数量，默认为128
        n_fft (int, optional): FFT窗口大小，默认为2048
        hop_length (int, optional): 跳跃长度，默认为512
    """
    # 创建保存的文件夹
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    try:
        # 加载音频文件
        y, sr = librosa.load(wav_path, sr=None)
        
        # 计算每个片段的采样点数
        samples_per_segment = int(segment_length * sr)
        len_append = samples_per_segment - len(y) % samples_per_segment

        y_append = np.zeros(len_append, dtype=y.dtype)  # 创建全0数组
        y = np.append(y, y_append)
        
        total_segments = len(y) // samples_per_segment
        # 处理每个音频片段
        for i in range(total_segments):
            # 提取片段
            y_segment = y[i * samples_per_segment : (i + 1) * samples_per_segment]
            
            # 计算梅尔频谱图
            melspec = librosa.feature.melspectrogram(
                y=y_segment,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels
            )
            
            # 转换为对数刻度
            logmelspec = librosa.power_to_db(melspec, ref=np.max)
            # 保存为NPY文件
            if info is None:
                npy_save_path = os.path.join(save_path, f"segment_{i}.npy")
            else:
                npy_save_path = os.path.join(save_path, f"{info['video_id']}_v{info['video_version']}_s{i}_p{info['label']}_f{info['face']}_l{info['leg']}_a{info['body']}_c{info['cry']}_com{info['comfort']}.npy")
            np.save(npy_save_path, logmelspec)
            
    except Exception as e:
        print(f"处理失败: {str(e)}")

class wav2npy_Tool():
    def __init__(self):
        self.TARGET_SR = 32000
        self.audio_duration = 10
        self.segment_length = 1.0
        self.spectrogram_extractor = Spectrogram(n_fft=1024, hop_length=320, 
            win_length=1024, window='hann', center=True, pad_mode='reflect', 
            freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=self.TARGET_SR, n_fft=1024, 
            n_mels=64, fmin=50, fmax=14000, ref=1.0, amin=1e-10, top_db=None, 
            freeze_parameters=True)
    def wav2npy(self, wav_path, save_path, info=None):
        # 创建保存的文件夹
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        try:
            audio_time_series, sample_rate = torchaudio.load(wav_path)
            audio_time_series = audio_time_series[0]
            if sample_rate != self.TARGET_SR:
                resampler = T.Resample(
                    orig_freq=sample_rate,
                    new_freq=self.TARGET_SR,
                    dtype=audio_time_series.dtype  # 保持数据类型一致
                )
                audio_time_series = resampler(audio_time_series)

            # 计算每个片段的采样点数
            samples_per_segment = int(self.segment_length * self.TARGET_SR)
            len_append = samples_per_segment - audio_time_series.shape[0] % samples_per_segment

            audio_time_series_append = audio_time_series[-len_append:]
            audio_time_series = torch.concat([audio_time_series, audio_time_series_append])

            preprocessed_audio = self.spectrogram_extractor(audio_time_series.unsqueeze(0))
            preprocessed_audio = self.logmel_extractor(preprocessed_audio).squeeze()

            # plot_logmel_spectrogram(preprocessed_audio, self.TARGET_SR, os.path.join(save_path, f"logmel.jpg"))
            
            total_segments = audio_time_series.shape[0] // samples_per_segment
            preprocessed_per_segment = preprocessed_audio.shape[0] // total_segments
            # 处理每个音频片段
            for i in range(total_segments):
                # 提取片段

                preprocessed_audio_segment = preprocessed_audio[i * preprocessed_per_segment : (i + 1) * preprocessed_per_segment, :]

                # plot_logmel_spectrogram(preprocessed_audio_segment, self.TARGET_SR, os.path.join(save_path, f"segment_{i}_new.jpg"))
                logmel_np = preprocessed_audio_segment.numpy()

                # 保存为NPY文件
                if info is None:
                    npy_save_path = os.path.join(save_path, f"segment_{i}_new.npy")
                else:
                    npy_save_path = os.path.join(save_path, f"{info['video_id']}_v{info['video_version']}_s{i}_p{info['label']}_f{info['face']}_l{info['leg']}_a{info['body']}_c{info['cry']}_com{info['comfort']}.npy")
                np.save(npy_save_path, logmel_np)
        except Exception as e:
            print(f"处理失败: {str(e)}")

    def wav2tensor(self, audio_path, data_path, save_path):
        # 正则表达式匹配
        pattern1 = r'/(\d+)-(\d+)_Android'
        pattern2 = r'/(\d+)-[^-]*-(\d+)\.wav$'
        pattern3 = r'/(\d+)-(\d+)\.wav$'
        all_file_names = [str(file) for file in Path(audio_path).glob("**/*") if file.is_file()]
        all_file_dic = {}
        for file_name in all_file_names:
            match = re.search(pattern1, file_name)
            if match is None:
                match = re.search(pattern2, file_name)
                if match is None:
                    match = re.search(pattern3, file_name)
                    if match is None:
                        print(f'file:{file_name} not match')
                        continue

            if not match is None:
                name = f"{match.group(1)}_v{int(match.group(2))}"
                all_file_dic[name] = file_name

        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocal_features = {"train":[], "val":[], "test":[]}
        for _, allset in data.items():
            for key in vocal_features:
                workset = allset[key]
                for item in workset:
                    name = f"{item['video_id']}_v{item['video_version']}"
                    sample_dic = {"name": name, "age": item["age"], "pain_score": item["label"], "file_path":all_file_dic[name]}
                    vocal_features[key].append(sample_dic)
        
        for key, items in vocal_features.items():
            vocal_embeddings = None
            file_path = [item["file_path"] for item in items]
            batches = len(file_path)//32 + 1
            bar = tqdm(total=batches, desc=f"Process {key}_set")
            for i in range(0, len(file_path), 32):
                process_file_path = file_path[i: i+32]
                embeddings = self.process_wav(process_file_path)
                if vocal_embeddings is None:
                    vocal_embeddings = embeddings
                else:
                    vocal_embeddings = torch.concat([vocal_embeddings, embeddings])
                bar.update(1)
            bar.close()
            for i, item in enumerate(items):
                item["feature"] = vocal_embeddings[i]
        
        torch.save(vocal_features, save_path)

    def process_wav(self, file_path_set):
        audio_tensors = []
        for wav_path in file_path_set:
            audio_time_series, sample_rate = torchaudio.load(wav_path)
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
                start_index = random.randrange(audio_time_series.shape[0] - self.audio_duration*self.TARGET_SR)
                audio_time_series = audio_time_series[start_index:start_index + self.audio_duration*self.TARGET_SR]
        
            audio_tensors.append(torch.FloatTensor(audio_time_series))
        audio_tensors = torch.stack(audio_tensors)

        processed_audio_tensors = self.spectrogram_extractor(audio_tensors)
        processed_audio_tensors = self.logmel_extractor(processed_audio_tensors)

        return processed_audio_tensors
            


# 可视化函数（可选）
def visualize_melspec(npy_path, save_path):
    """可视化梅尔频谱图"""
    logmelspec = np.load(npy_path)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        logmelspec,
        sr=44100,
        x_axis='time',
        y_axis='mel',
        hop_length=512
    )
    plt.colorbar(format='%+2.0f dB')
    plt.title('梅尔频谱图')
    plt.tight_layout()
    plt.savefig(save_path)

def mel_frequencies(n_mels=64, fmin=50.0, fmax=14000.0):
    """
    手动计算梅尔刻度对应的中心频率（和librosa/torchaudio逻辑一致）
    :param n_mels: 梅尔箱数量
    :param fmin: 最低频率
    :param fmax: 最高频率
    :return: 梅尔频率数组，shape=[n_mels]
    """
    # 梅尔刻度转换公式：mel = 2595 * log10(1 + f/700)
    def hz_to_mel(hz):
        return 2595 * math.log10(1 + hz / 700)
    
    def mel_to_hz(mel):
        return 700 * (10 ** (mel / 2595) - 1)
    
    # 计算梅尔刻度的上下限
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    
    # 生成等间距的梅尔点，再转回Hz
    mel_points = np.linspace(mel_min, mel_max, n_mels)
    hz_points = [mel_to_hz(m) for m in mel_points]
    return np.array(hz_points)

def plot_logmel_spectrogram(logmel_tensor, sample_rate, save_path, hop_length=320, n_mels=64):
    """
    可视化对数梅尔频谱图
    :param logmel_tensor: 经过logmel_extractor后的张量，shape=[1, 1, T, F]
    :param sample_rate: 音频采样率（32000）
    :param hop_length: STFT的步长（320）
    :param n_mels: 梅尔箱数量（64）
    """
    # 步骤1：张量转NumPy数组，并调整维度（去掉batch和channel维度）
    # 输入shape: [1, 1, T, F] → 转为 [T, F]
    logmel_np = logmel_tensor.squeeze().cpu().numpy()  # squeeze去掉维度为1的轴
    
    # 步骤2：计算时间轴和频率轴的刻度
    # 时间轴：T个时间步 → 对应实际时间（秒）
    time_steps = logmel_np.shape[0]
    time_axis = np.arange(time_steps) * hop_length / sample_rate  # 每个时间步的实际时间
    # 频率轴：梅尔箱对应的中心频率（可选，也可直接用梅尔箱索引）
    mel_f = mel_frequencies(
        n_mels=n_mels,
        fmin=50,
        fmax=14000,
    )
    
    # 步骤3：绘制热力图
    plt.figure(figsize=(12, 6))
    # 热力图：cmap选'viridis'/'jet'（音频可视化常用），origin='lower'让时间轴从下到上
    im = plt.imshow(
        logmel_np.T,  # 转置为[F, T]，适配imshow的[行,列]（行=频率，列=时间）
        aspect='auto',
        origin='lower',
        cmap='viridis',
        extent=[0, time_axis[-1], mel_f[0], mel_f[-1]]
    )
    
    # 步骤4：添加标签和颜色条
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Frequency (Hz)', fontsize=12)
    plt.title('Log-Mel Spectrogram', fontsize=14)
    plt.colorbar(im, label='Log Power (dB)')  # 颜色条表示对数功率
    plt.tight_layout()
    plt.savefig(save_path)
    
if __name__ == "__main__":
    # save_path = "your_save_path"
    # if not os.path.exists(save_path):
    #     os.mkdir(save_path)
    # audio_path = "your_audio_path/audio.wav"
    # sv = separate_vocal()
    # sv.wav2vocal(audio_path, save_path)

    # wav_path = "your_wav_path/audio.wav"
    # save_path = "your_save_path"
    # if not os.path.exists(save_path):
    #     os.mkdir(save_path)
    # wav2npy(wav_path, save_path)
    # # 可视化所有.npy 文件
    # for entry in os.listdir(save_path):
    #     if entry.lower().endswith('.npy') and not entry.lower().endswith('_new.npy'):
    #         visualize_melspec(os.path.join(save_path, entry), os.path.join(save_path, os.path.splitext(entry)[0] + '.jpg'))

    # wav_tool = wav2npy_Tool()
    # wav_tool.wav2tensor("/wav", "/dataset/data.json", "/vocal_processed.pt")
    
    # wav_path = "your_wav_path/audio.wav"
    # save_path = "your_save_path"
    # draw_wav(wav_path, save_path)  

    wav_tool = wav2npy_Tool()
    wav_path = ["your_wav_path/audio.wav"]
    vocal_tensor = wav_tool.process_wav(wav_path)
    for i, path in enumerate(wav_path):
        name = path.split("/")[-1]
        plot_logmel_spectrogram(vocal_tensor[i, :], 32000, os.path.join("your_save_path", f"{name}.png"))
