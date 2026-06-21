import re
import sys
from scipy import stats
from msclap import CLAP
import torch.nn.functional as F
import json
from pathlib import Path
from tqdm import tqdm
import torch
from scipy.stats import wasserstein_distance
from scipy.stats import gaussian_kde
from sklearn.neighbors import KernelDensity
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Union

# 设置中文显示
plt.rcParams["font.family"] = ["AR PL UKai CN"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

attr_descriptor = ["whimpering", "soft whimpering", "occasional whimpering", "child's whimpering", "moaning", "moderate moaning", "continuous moaning", "child's moaning",
                "crying", "loud crying", "persistent crying", "child's crying", "screaming", "shrill screaming", "sobbing", "screaming and sobbing", "child's screaming",
                "complaints", "faint complaints", "occasional complaints", "child's complaints", "clear complaints", "frequent complaints", "sob", "child's sob", "cry",
                "child's cry", "scream", "child's scream", "contented", "soft contented", "contented noises", "cooing", "gentle cooing", "child's cooing", "breathing",
                "quiet breathing", "child's breathing", "murmuring", "murmuring to self", "self-murmuring","calm responses","child's calm replies", "sighs", "relaxed sighs",
                "child's sighing", "gentle sighs", "quiet sighs", "consolable", "quick to calm", "moderately consolable", "unconsolable", "hard to console", "beeping",
                "faint beeping", "continuous beeping", "monitor beeping", "muted beeping", "alerts", "intermittent alerts", "monitor alerts",
                "murmurs", "soft murmurs", "staff murmurs", "whispers", "staff whispers", "distant whispers", "talk", "staff talk", "soft staff talk",
                "conversation", "medical staff conversation", "discussion", "staff discussion", "communication", "loud staff communication", "instructions",
                "whispered instructions", "staff instructions", "noise", "environmental noise", "low-level noise", "ambient noise", "soft noise", "rustle",
                "environmental rustle", "bed linens rustle", "rustling", "bed linens rustling", "hum", "monitor hum", "equipment hum", "distant hum", "chaotic noise",
                "chaotic background", "nearly silent", "barely audible", "quiet", "still environment", "silent", "silent rest", "no audible sounds"]

def get_vocal_features(model, audio_path, data_path, save_path):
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
            embeddings = model.get_audio_embeddings(process_file_path, resample=True)
            embeddings = embeddings.cpu()
            if vocal_embeddings is None:
                vocal_embeddings = embeddings
            else:
                vocal_embeddings = torch.concat([vocal_embeddings, embeddings])
            bar.update(1)
        bar.close()
        for i, item in enumerate(items):
            item["feature"] = vocal_embeddings[i]
    
    torch.save(vocal_features, save_path)

def get_text_features(model, save_path):
    # seen = set()  # 记录已遍历过的元素
    # duplicates = []

    # for item in attr_descriptor:
    #     if item in seen and item not in duplicates:  # 已出现且未加入结果
    #         duplicates.append(item)
    #     seen.add(item)  # 标记为已遍历

    # print("重复的项：", duplicates)
    text_features = {}
    text_embeddings = model.get_text_embeddings(attr_descriptor)
    text_embeddings = text_embeddings.cpu()
    for i, text in enumerate(attr_descriptor):
        text_features[text] = text_embeddings[i]
    
    torch.save(text_features, save_path)

def get_features(text_path, vocal_path):
    text_features = torch.load(text_path)
    vocal_dic = torch.load(vocal_path)
    vocal_train_set = vocal_dic["train"]

    vocal_train_set = [item for item in vocal_train_set if item["age"] != "8+"]

    painless_features = torch.stack([item["feature"] for item in vocal_train_set if item["pain_score"] <= 3])
    pain_features = torch.stack([item["feature"] for item in vocal_train_set if item["pain_score"] > 3])

    # # 设定目标样本数
    # n_pain = pain_features.shape[0]
    # n_painless_target = n_pain

    # # 生成随机排列的索引（纯PyTorch）
    # # torch.randperm(n)：生成0~n-1的随机排列
    # random_perm = torch.randperm(painless_features.shape[0])
    # painless_indices = random_perm[:n_painless_target]

    # # 截取子集
    # painless_downsampled = painless_features[painless_indices]

    return text_features, painless_features, pain_features

def calc_similarity_seq(text_vec, face_vectors):
    sims = text_vec @ face_vectors.t()
    return sims.detach().numpy()

def kl_divergence(p, q):
    """KL散度（基于KDE）"""
    kde_p = KernelDensity(kernel='gaussian', bandwidth=0.1).fit(p.reshape(-1, 1))
    kde_q = KernelDensity(kernel='gaussian', bandwidth=0.1).fit(q.reshape(-1, 1))
    x = np.linspace(min(p.min(), q.min()), max(p.max(), q.max()), 100).reshape(-1, 1)
    log_p = kde_p.score_samples(x)
    log_q = kde_q.score_samples(x)
    return np.sum(np.exp(log_p) * (log_p - log_q)) * (x[1] - x[0])

def js_distance(p_seq, q_seq, bandwidth=0.1):
    """
    计算两个相似度序列的JS距离（范围[0,1]）
    p_seq: 疼痛相似度序列（numpy数组）
    q_seq: 非疼痛相似度序列（numpy数组）
    bandwidth: KDE带宽（控制分布平滑度，需调整）
    """
    # 步骤1：用KDE将离散序列转换为连续概率分布（与双向KL逻辑一致）
    min_val = min(p_seq.min(), q_seq.min())
    max_val = max(p_seq.max(), q_seq.max())
    x = np.linspace(min_val, max_val, 200)  # 采样200个点，平衡精度和效率
    
    # 拟合KDE模型，得到概率密度函数（PDF）
    kde_p = gaussian_kde(p_seq, bw_method=bandwidth)
    kde_q = gaussian_kde(q_seq, bw_method=bandwidth)
    p_pdf = kde_p(x)
    q_pdf = kde_q(x)
    
    # 步骤2：添加极小值，避免log(0)错误
    eps = 1e-10
    p_pdf = np.clip(p_pdf, eps, None)
    q_pdf = np.clip(q_pdf, eps, None)
    
    # 步骤3：计算混合分布M = (P + Q)/2
    m_pdf = (p_pdf + q_pdf) / 2
    
    # 步骤4：计算JS距离（KL(P||M) + KL(Q||M)）/ 2
    kl_pm = np.sum(p_pdf * np.log(p_pdf / m_pdf)) * (x[1] - x[0])  # 数值积分
    kl_qm = np.sum(q_pdf * np.log(q_pdf / m_pdf)) * (x[1] - x[0])
    js = (kl_pm + kl_qm) / 2
    
    # 步骤5：归一化到[0,1]（JS理论上已在[0, log2]，除以log2映射到[0,1]）
    js = js / np.log(2)
    js = np.clip(js, 0, 1)  # 确保不超出范围
    return js

def get_attr(model, text_features, features1, features2, des=["painless", "pain"],threshold_p=0.05, sim_threshold=0.85):
    # 遍历所有文本向量，计算差异指标
    key_attributes = []
    for text, t_vec in text_features.items():
        sim1 = model.cos_sim(t_vec, features1).detach().numpy()
        sim2 = model.cos_sim(t_vec, features2).detach().numpy()
        
        # 计算核心指标
        mean_diff = abs(sim1.mean() - sim2.mean())
        wasserstein = wasserstein_distance(sim1, sim2)
        kl = (kl_divergence(sim1, sim2) + kl_divergence(sim2, sim1)) / 2  # 双向KL均值
        js = js_distance(sim1, sim2)
        u_stat, p_value = stats.mannwhitneyu(sim1, sim2, alternative='two-sided')

        # 第一步：筛选高区分性属性（满足显著性）
        if p_value < threshold_p:
            # 计算偏向性统计量
            mu1 = np.mean(sim1)
            mu2 = np.mean(sim2)
            mean_diff = mu1 - mu2  # 均值差
            
            # 第二步：判断偏向性
            if mean_diff > 0:
                bias_label = des[0]
            elif mean_diff < 0:
                bias_label = des[1]
            else:
                bias_label = "None"  # 差异未达阈值，暂不归类

            # 合并 sim1 + sim2，计算整体最小/最大值，后续归一化要用到
            sim_all = np.concatenate([sim1, sim2])  # 把两个数组拼在一起
            sim_total_min = np.min(sim_all)
            sim_total_max = np.max(sim_all)
            
            # 存储结果（包含索引、向量、指标、偏向性标签）
            key_attributes.append({
                "text": text,
                "text_vector": t_vec,
                "wasserstein": wasserstein,
                "kl": kl,
                "js": js,
                "p_value": p_value,
                "mean_diff": mean_diff,
                "bias_label": bias_label,
                "sim_min": sim_total_min,
                "sim_max": sim_total_max
            })
        else:
            pass
            # print(f"{text}: {p_value}, 不满足显著性")

    # 按区分能力排序（Wasserstein距离降序）
    key_attributes.sort(key=lambda x: x["wasserstein"], reverse=True)
    non_redundant_attrs = remove_redundant_attrs(key_attributes, sim_threshold)

    return non_redundant_attrs

def remove_redundant_attrs(attrs_data, sim_threshold=0.85):
    """
    贪心聚类去重：剔除向量空间中过于相似的冗余属性
    attrs_data: 排序后的属性数据列表
    sim_threshold: 相似度阈值（≥该值视为冗余，建议0.8~0.9，需根据数据调整）
    return: 去重后的属性列表
    """
    # 初始化：保留第一个属性（区分能力最强）
    non_redundant = [attrs_data[0]]
    
    # 遍历剩余属性，判断是否冗余
    for attr in attrs_data[1:]:
        is_redundant = False  # 标记是否冗余
        current_vec = attr["text_vector"]
        
        # 计算当前属性与所有已保留属性的余弦相似度
        for kept_attr in non_redundant:
            kept_vec = kept_attr["text_vector"]
            # 余弦相似度 = 归一化向量的点积
            current_vec = current_vec/torch.norm(current_vec, dim=-1, keepdim=True)
            kept_vec = kept_vec/torch.norm(kept_vec, dim=-1, keepdim=True)

            cos_sim = current_vec @ kept_vec
            
            # 若相似度≥阈值，视为冗余，跳出循环
            if cos_sim >= sim_threshold:
                is_redundant = True
                break
        
        # 非冗余则保留
        if not is_redundant:
            non_redundant.append(attr)
    
    return non_redundant

def get_topk_attr(attr, des=["painless", "pain"], topk=10):
    attr1 = [item for item in attr if item['bias_label'] == des[0]]
    attr1.sort(key=lambda x: x["wasserstein"], reverse=True)
    topk_attr1 = attr1[:topk]
    attr2 = [item for item in attr if item['bias_label'] == des[1]]
    attr2.sort(key=lambda x: x["wasserstein"], reverse=True)
    topk_attr2 = attr2[:topk]

    topk_attr = topk_attr1 + topk_attr2
    topk_attr.sort(key=lambda x: x["wasserstein"], reverse=True)

    text = [item["text"] for item in topk_attr]
    distance = [round(item["wasserstein"], 2) for item in topk_attr]
    categories = [item['bias_label'] for item in topk_attr]

    return text, distance, categories

def plot_categorical_bar(
    x_data: List[str],          # x轴数据（柱状图的每个柱子名称）
    y_data: List[Union[int, float]],  # y轴数据（柱子高度）
    categories: List[str],      # 每个柱子对应的类别（用于填色）
    save_path: Optional[str],   # 保存路径
    color_map: Optional[Dict[str, str]] = None,  # 自定义类别-颜色映射（可选）
    title: str = "Categorical Bar Chart",  # 图表标题
    x_label: str = "X Axis",    # x轴标签
    y_label: str = "Y Axis",    # y轴标签
    figsize: tuple = (10, 6),   # 图表尺寸
    rotation: int = 45,         # x轴标签旋转角度（避免重叠）
    fontsize: int = 10,         # 基础字体大小
) -> None:
    """
    按类别填色的柱状图绘制函数
    :param x_data: x轴每个柱子的名称
    :param y_data: 每个柱子的高度数据
    :param categories: 每个柱子对应的类别（与x_data、y_data一一对应）
    :param color_map: 自定义颜色映射（键：类别名，值：颜色值，如"red"/"#FF0000"）
    :param title: 图表标题
    :param x_label: x轴标签
    :param y_label: y轴标签
    :param figsize: 图表尺寸（宽，高）
    :param rotation: x轴标签旋转角度
    :param fontsize: 字体大小
    :param save_path: 图表保存路径（None则不保存，仅显示）
    """
    # 校验输入数据长度一致
    if len(x_data) != len(y_data) != len(categories):
        raise ValueError("x_data、y_data、categories 长度必须一致！")
    
    # 创建图表和坐标轴
    fig, ax = plt.subplots(figsize=figsize)
    
    # 自动生成颜色映射（如果未自定义）
    unique_categories = list(set(categories))  # 所有唯一类别
    if color_map is None:
        # 从matplotlib默认颜色库中生成颜色（支持多类别）
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_categories)))
        color_map = dict(zip(unique_categories, colors))
    
    # 为每个柱子分配颜色（根据类别）
    bar_colors = [color_map[cat] for cat in categories]
    
    # 绘制柱状图
    bars = ax.bar(
        x=x_data,
        height=y_data,
        color=bar_colors,
        edgecolor='black',  # 柱子边框颜色（增强区分度）
        linewidth=0.5
    )
    
    # 设置图表样式
    # ax.set_title(title, fontsize=fontsize + 2, pad=20)
    ax.set_xlabel(x_label, fontsize=fontsize, labelpad=10)
    ax.set_ylabel(y_label, fontsize=fontsize, labelpad=10)
    ax.set_xticklabels(x_data, rotation=rotation, fontsize=fontsize - 2, ha='right')
    # ax.tick_params(axis='x', rotation=rotation, labelsize=fontsize - 2)
    ax.tick_params(axis='y', labelsize=fontsize - 2)
    
    # 添加数值标签（在每个柱子顶部显示y值）
    for bar, value in zip(bars, y_data):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2.,  # x坐标（柱子中心）
            height + max(y_data)*0.01,         # y坐标（柱子顶部+1%高度偏移）
            f"{value}",                        # 显示的数值
            ha='center', va='bottom',          # 水平/垂直居中
            fontsize=fontsize - 2
        )
    
    # 创建图例（按唯一类别显示）
    legend_elements = [plt.Rectangle((0,0),1,1, color=color_map[cat], label=cat) 
                       for cat in unique_categories]
    ax.legend(handles=legend_elements, fontsize=fontsize - 2, loc='upper right')
    
    # 调整布局（避免标签被截断）
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"图表已保存至：{save_path}")

    
    # 清理内存（避免多图绘制时重叠）
    plt.close()

def get_age_attr(age1_path, age2_path):
    age1_dic = torch.load(age1_path)
    age2_dic = torch.load(age2_path)

    age1_attr = age1_dic["painless"]["text"] + age1_dic["pain"]["text"]
    age2_attr = age2_dic["painless"]["text"] + age2_dic["pain"]["text"]

    age1_set = set(age1_attr)
    age2_set = set(age2_attr)

    intersection = age1_set & age2_set
    diff1 = age1_set - age2_set
    diff2 = age2_set - age1_set
    union = age1_set | age2_set

    print(f"交集大小：{len(intersection)}")
    print(f"并集大小：{len(union)}")
    print(f"age1特殊属性{len(diff1)}个",diff1)
    print(f"age2特殊属性{len(diff2)}个",diff2)

    age_attr_dic = {"shared":{"text":[], "features":[]}, "age1":{"text":[], "features":[]}, "age2":{"text":[], "features":[]}}
    for text in intersection:
        age_attr_dic['shared']["text"].append(text)
        if text in age1_dic["painless"]["text"]:
            index = age1_dic["painless"]["text"].index(text)
            age_attr_dic['shared']["features"].append(age1_dic["painless"]["features"][index])
        else:
            index = age1_dic["pain"]["text"].index(text)
            age_attr_dic['shared']["features"].append(age1_dic["pain"]["features"][index])

    for text in diff1:
        age_attr_dic['age1']["text"].append(text)
        if text in age1_dic["painless"]["text"]:
            index = age1_dic["painless"]["text"].index(text)
            age_attr_dic['age1']["features"].append(age1_dic["painless"]["features"][index])
        else:
            index = age1_dic["pain"]["text"].index(text)
            age_attr_dic['age1']["features"].append(age1_dic["pain"]["features"][index])
    
    for text in diff2:
        age_attr_dic['age2']["text"].append(text)
        if text in age2_dic["painless"]["text"]:
            index = age2_dic["painless"]["text"].index(text)
            age_attr_dic['age2']["features"].append(age2_dic["painless"]["features"][index])
        else:
            index = age2_dic["pain"]["text"].index(text)
            age_attr_dic['age2']["features"].append(age2_dic["pain"]["features"][index])
    
    return age_attr_dic

if __name__ == "__main__":
    clap_model = CLAP(model_fp = "your_model_path/CLAP_weights_2023.pth", version = '2023', use_cuda=False)
    # audio_path = "/Pain_data/wav"
    # data_path = "/dataset/data.json"
    # save_path = "your_save_path/vocal_features.pt"
    # get_vocal_features(clap_model, audio_path, data_path, save_path)

    # save_path = "your_save_path/text_features.pt"
    # get_text_features(clap_model, save_path)

    text_path = "your_save_path/text_features.pt"
    vocal_path = "your_save_path/vocal_features.pt"
    text_features, painless_features, pain_features = get_features(text_path, vocal_path)

    non_redundant_attrs = get_attr(clap_model, text_features, painless_features, pain_features)

    result_dict = {}
    for item in non_redundant_attrs:
        text = item["text"]
        min_val = item["sim_min"]
        max_val = item["sim_max"]
        result_dict[text] = [min_val, max_val]

    save_path = "your_save_path/age0-7_attr_range.pt"
    torch.save(result_dict, save_path)

    topk_text, topk_dis, topk_cls = get_topk_attr(non_redundant_attrs)
    plot_categorical_bar(topk_text, topk_dis, topk_cls, save_path="your_save_path/topk_attr.png",title="前10个无痛/疼痛属性区分度",x_label="text", y_label="dis", color_map={"painless":"#5774aa", "pain":"#e09063"})

    # 输出结果（可视化关键信息）
    for i, attr in enumerate(non_redundant_attrs):
        print(f"排名{i+1} | 文本：{attr['text']} | 偏向：{attr['bias_label']}")
        print(f"  - 均值差：{attr['mean_diff']:.2f} | Wasserstein距离: {attr['wasserstein']:.2f} | KL距离: {attr['kl']} | JS距离: {attr['js']} | p值: {attr['p_value']:.4f}\n")

    attr_dic = {"painless":{"text":[],"features":[]}, "pain":{"text":[],"features":[]},}
    print("非疼痛描述")
    for i, attr in enumerate(non_redundant_attrs):
        if attr['bias_label'] == "painless":
            print(f"{attr['text']}")
            attr_dic["painless"]["text"].append(attr['text'])
            attr_dic["painless"]["features"].append(attr['text_vector'])
    print("疼痛描述")
    for i, attr in enumerate(non_redundant_attrs):
        if attr['bias_label'] == "pain":
            print(f"{attr['text']}")
            attr_dic["pain"]["text"].append(attr['text'])
            attr_dic["pain"]["features"].append(attr['text_vector'])

    torch.save(attr_dic, "your_save_path/age8+_attr_dic.pt")

    age_attr_dic = get_age_attr("your_save_path/age0-7_attr_dic.pt", "your_save_path/age8+_attr_dic.pt")
    torch.save(age_attr_dic, "your_save_path/age_attr_dic.pt")