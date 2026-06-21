import argparse
import sys
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset.pain_dataset import WeightedPainDataset
from torchvision.transforms import ToTensor, Resize, Normalize
from torch import nn
import os
from dataset import collate_time_weight
from model.frame_model import Frame_Backbone
from model.moe import Experts, Moe_Age_Fusion, Moe_Top1_Fusion, RouteExperts, MultiModalExperts, AttrRouteExperts, MultiModalAttrRouteExperts,AttrRouteExperts_age, MultiModalAttrRouteExperts_age
from model.emoclip.video_clip import VClip
from model.msclap import CLAP
import numpy as np
import matplotlib.pyplot as plt
from dataset import VocalNormalize
from dataset.data_transform import ConsistentCompose

# 设置中文显示
plt.rcParams["font.family"] = ["AR PL UKai CN"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def get_dataloader(batch_size, data_info, data_path, modal_set, num_workers, centers, age):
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
    # train_set = PainDataset(data_info, data_path, modal_set, "train", centers=centers, age=age, transformer_set=transformer_set)
    # val_set = PainDataset(data_info, data_path, modal_set, "val", centers=centers, age=age, transformer_set=transformer_set) 
    # test_set = PainDataset(data_info, data_path, modal_set, "test", centers=centers, age=age, transformer_set=transformer_set)

    # collate_fn = collate_time
    
    train_set = WeightedPainDataset(data_info, data_path, modal_set, "train", centers=centers, age=age, transformer_set=transformer_set)
    val_set = WeightedPainDataset(data_info, data_path, modal_set, "val", centers=centers, age=age, transformer_set=transformer_set) 
    test_set = WeightedPainDataset(data_info, data_path, modal_set, "test", centers=centers, age=age, transformer_set=transformer_set)

    collate_fn = collate_time_weight

    train_loader = DataLoader(train_set, batch_size=batch_size,num_workers=num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader

def get_clip_model(modal_set, age_split=False):
    clip_model_dic = {}
    attr_text_dic = {}
    if "face" in modal_set:
        clip_model = VClip()
        clip_model = torch.nn.DataParallel(clip_model)
        clip_model.load_state_dict(torch.load("your_model_path/downstream.pth"))
        clip_model = clip_model.module
        clip_model = clip_model.cuda()
        clip_model.eval()

        if age_split:
            attr_text = {}
            age_attr_dic = torch.load("your_model_path/age_attr_dic.pt")
            for key in age_attr_dic:
                attr_text[key] = torch.stack(age_attr_dic[key]["features"]).cuda()
        else:
            attr_dic = torch.load("your_model_path/attr_dic.pt")
            painless_attr = torch.stack(attr_dic["painless"]["features"])
            pain_attr = torch.stack(attr_dic["pain"]["features"])
            attr_text = torch.concat([painless_attr, pain_attr])
            attr_text = attr_text.cuda()

        clip_model_dic["face"] = clip_model
        attr_text_dic["face"] = attr_text

    if "vocal" in modal_set:
        clip_model = CLAP(model_fp = "your_model_path/CLAP_weights_2023.pth", version = '2023', use_cuda=True)

        if age_split:
            attr_text = {}
            age_attr_dic = torch.load("your_model_path/age_attr_dic.pt")
            for key in age_attr_dic:
                attr_text[key] = torch.stack(age_attr_dic[key]["features"]).cuda()
        else:
            attr_dic = torch.load("your_model_path/attr_dic.pt")
            painless_attr = torch.stack(attr_dic["painless"]["features"])
            pain_attr = torch.stack(attr_dic["pain"]["features"])
            attr_text = torch.concat([painless_attr, pain_attr])
            attr_text = attr_text.cuda()

        clip_model_dic["vocal"] = clip_model
        attr_text_dic["vocal"] = attr_text

    return clip_model_dic, attr_text_dic

def eval_data(model, dataloader, clip_model=None, attr_text=None):
    # 存储结果
    all_predictions = []
    all_labels = []
    all_sample_names = []
    all_sample_ages = []
    all_sample_experts = []
    all_errors = []
    loss = nn.L1Loss()

    with torch.no_grad():  # 禁用梯度计算以提高效率
        for batch in tqdm(dataloader, desc="Evaluating"):
            inputs, labels, _, sample_info = batch

            for key in inputs:
                if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                    inputs[key] = inputs[key].cuda()
                else:
                    inputs[key] = [i.cuda() for i in inputs[key]]
            labels = labels.cuda()
            
            # 前向传播
            if isinstance(model, Moe_Age_Fusion):
                outputs,_ = model(inputs)
            elif isinstance(model, Moe_Top1_Fusion):
                outputs,face_id,vocal_id = model(inputs)
                expert_id = f"{face_id}{vocal_id}"
            elif isinstance(model, Experts):
                outputs, expert_id = model(inputs)
                expert_id = [expert_id]
            elif isinstance(model, RouteExperts):
                outputs, expert_id = model(inputs)
                expert_id = expert_id.cpu().numpy()
            elif isinstance(model, AttrRouteExperts):
                if "face_vector" in inputs:
                    attr_sim = clip_model["face"].cos_sim(attr_text["face"], inputs["face_vector"])
                elif "vocal_vector" in inputs:
                    attr_sim = clip_model["vocal"].cos_sim(attr_text["vocal"], inputs["vocal_vector"])
                outputs, expert_id = model(inputs, attr_sim)
                expert_id = expert_id.cpu().numpy()
            elif isinstance(model, AttrRouteExperts_age):
                if "face_vector" in inputs:
                    attr_sim = {}
                    for key in attr_text["face"]:
                        attr_sim[key] = clip_model["face"].cos_sim(attr_text["face"][key], inputs["face_vector"])
                    attr_sim["age"] = [item["age"] for item in sample_info]
                elif "vocal_vector" in inputs:
                    attr_sim = {}
                    for key in attr_text["vocal"]:
                        attr_sim[key] = clip_model["vocal"].cos_sim(attr_text["vocal"][key], inputs["vocal_vector"])
                    attr_sim["age"] = [item["age"] for item in sample_info]
                outputs, expert_id = model(inputs, attr_sim)
                expert_id = expert_id.cpu().numpy()
            elif isinstance(model, MultiModalAttrRouteExperts):
                face_attr_sim = clip_model["face"].cos_sim(attr_text["face"], inputs["face_vector"])
                vocal_attr_sim = clip_model["vocal"].cos_sim(attr_text["vocal"], inputs["vocal_vector"])
                outputs = model(inputs, face_attr_sim, vocal_attr_sim)
                expert_id = [0 for i in range(len(outputs))]
            elif isinstance(model, MultiModalAttrRouteExperts_age):
                face_attr_sim = {}
                for key in attr_text["face"]:
                    face_attr_sim[key] = clip_model["face"].cos_sim(attr_text["face"][key], inputs["face_vector"])
                face_attr_sim["age"] = [item["age"] for item in sample_info]

                vocal_attr_sim = {}
                for key in attr_text["vocal"]:
                    vocal_attr_sim[key] = clip_model["vocal"].cos_sim(attr_text["vocal"][key], inputs["vocal_vector"])
                vocal_attr_sim["age"] = [item["age"] for item in sample_info]
                outputs = model(inputs, face_attr_sim, vocal_attr_sim)
                expert_id = [0 for i in range(len(outputs))]
            else:
                outputs = model(inputs)
                expert_id = [0 for i in range(len(outputs))]
            outputs = outputs.squeeze(1)
            outputs = torch.clamp(outputs, 0.0, 1.0)

            # 计算 L1 误差（MAE）
            error = torch.abs(labels - outputs)
            
            # 收集结果
            all_predictions.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_errors.extend(error.cpu().numpy())
            all_sample_names.extend([info["name"] for info in sample_info])
            all_sample_ages.extend([info["age"] for info in sample_info])
            all_sample_experts.extend(expert_id)
            
    
    # 创建 DataFrame
    results_df = pd.DataFrame({
        'sample_name': all_sample_names,
        'label': [i*10 for i in all_labels],
        'prediction': [i*10 for i in all_predictions],
        'l1_error': [i*10 for i in all_errors],
        'age': all_sample_ages,
        'expert_id': all_sample_experts
    })
    return results_df

def eval_model(model_path, save_path, data_info, data_path, modal_set, num_workers, centers, eval_set, args):
    """
    model_path: 模型路径
    save_path: 评估数据保存路径
    data_info: 数据信息路径
    data_path: 数据存放路径
    modal_set: 模态集（face,vocal,frame）
    num_workers: dataloader进程数
    centers: 选取的中心
    eval_set: 选取的评估数据集
    """
    if len(modal_set) < 2:
        modal = modal_set[0]
        if modal == "face":
            clip_model, attr_text = None, None
            # model = Resnet_Rnn_Backbone()
            # model = Resnet_AgeAttn_Rnn_Backbone()
            # model = Experts(modal,5)
            model = RouteExperts(modal, args.face_num)
            # model = AttrRouteExperts(modal, args.face_num)
            # model = AttrRouteExperts_age(modal,args.face_num)
            # clip_model, attr_text = get_clip_model(modal_set, age_split=False)
            # model = Clip_Mlp(modal)
        elif modal == "vocal":
            # model = Spectrogram_Backbone()
            # model = Spectrogram_AgeAttn_Backbone()
            # model = Experts(modal,5)
            # model = Spectrogram_Mouth_Backbone()
            model = RouteExperts(modal, args.vocal_num)
            # model = AttrRouteExperts(modal, args.vocal_num)
            # model = AttrRouteExperts_age(modal,args.vocal_num)
            # clip_model, attr_text = get_clip_model(modal_set, age_split=False)
            # model = Clip_Mlp(modal)
            # model = Spectrogram_Backbone_new()
            # model = Spectrogram_AgeAttn_Backbone_new()
        elif modal == "frame":
            model = Frame_Backbone()
    elif len(modal_set) == 2:
        # model = MultiModalFusionModel(None, None, Resnet_Rnn_Backbone(), Spectrogram_Backbone_new(), CrossAttnFusionModal(), age_input=False)
        # model = Clip_Concat_Mlp()
        # model = Clip_Crs_Mlp()
        # model = MultiModalFrameFusionModel(None, None, Resnet_Rnn_Backbone, Spectrogram_Backbone)
        # model = MultiModalMixFusionNet(None, None, Resnet_Rnn_Backbone, Spectrogram_Backbone)
        # model = MultiExperts(modal_set, {"face":3, "vocal":3})
        # model = FusionExperts(2)
        # model = Moe_Age_Fusion()
        # model = Moe_Top1_Fusion(4,4)
        model = MultiModalExperts(args.face_num,args.vocal_num)
        # model = MultiModalAttrRouteExperts(args.face_num,args.vocal_num)
        # model = MultiModalAttrRouteExperts_age(args.face_num,args.vocal_num)
        # clip_model, attr_text = get_clip_model(modal_set, age_split=False)

    checkpoint = torch.load(model_path)
    if not isinstance(model, nn.Module):
        model.load_state_dict(checkpoint)
        # if len(modal_set) > 1:
        #     for i in range(4):
        #         for j in range(4):
        #             expert_path = os.path.join(save_path, f"e{i}{j}_checkpoint.pth.tar")
        #             model.fusion_experts[i][j].load_state_dict(torch.load(expert_path)["state_dict"])
        model.tocuda()
        model.eval()
    else:
        model.load_state_dict(checkpoint['state_dict'])
        # 设置为评估模式
        model = model.cuda()
        model.eval()

    all_train_pre = []
    all_val_pre = []
    all_test_pre = []
    all_train_label = []
    all_val_label = []
    all_test_label = []
    train_loss = []
    train_rmse = []
    train_pcc = []
    train_ccc = []
    val_loss = []
    val_rmse = []
    val_pcc = []
    val_ccc = []
    test_loss = []
    test_rmse = []
    test_pcc = []
    test_ccc = []
    for center in centers:
        csv_save_path = os.path.join(save_path, f"{center}")
        if not os.path.exists(csv_save_path):
            os.mkdir(csv_save_path)
        train_loader, val_loader, test_loader = get_dataloader(1, data_info, data_path, modal_set, num_workers, [center], "all")
        for set_type in eval_set:
            print(f"{center} {set_type} evaling...")
            if isinstance(model, AttrRouteExperts) or isinstance(model, MultiModalAttrRouteExperts) or isinstance(model, AttrRouteExperts_age) or isinstance(model, MultiModalAttrRouteExperts_age):
                df = eval_data(model, eval(f"{set_type}_loader"), clip_model, attr_text)
            else:
                df = eval_data(model, eval(f"{set_type}_loader"))
            eval(f"all_{set_type}_pre").extend(df['prediction'])
            eval(f"all_{set_type}_label").extend(df['label'])
            eval(f"{set_type}_loss").append(df['l1_error'].mean())
            rmse, pcc, ccc = cal_rmse_pcc_ccc(df['prediction'], df['label'])
            eval(f"{set_type}_rmse").append(rmse)
            eval(f"{set_type}_pcc").append(pcc)
            eval(f"{set_type}_ccc").append(ccc)
            # 保存到 CSV
            df.to_csv(os.path.join(csv_save_path, f"{set_type}.csv"), float_format='%.2f', index=False)
    
    centers.insert(0, "所有")
    for set_type in eval_set:
        eval(f"{set_type}_loss.insert(0,sum(abs(a - b) for a, b in zip(all_{set_type}_pre, all_{set_type}_label)) / len(all_{set_type}_pre))")
        rmse, pcc, ccc = eval(f"cal_rmse_pcc_ccc(all_{set_type}_pre, all_{set_type}_label)")
        eval(f"{set_type}_rmse").insert(0,rmse)
        eval(f"{set_type}_pcc").insert(0,pcc)
        eval(f"{set_type}_ccc").insert(0,ccc)
    # 保存平均loss
    df = pd.DataFrame({
        'center': centers,
        'train_loss': train_loss,
        'train_rmse': train_rmse,
        'train_pcc': train_pcc,
        'train_ccc': train_ccc,
        'val_loss': val_loss,
        'val_rmse': val_rmse,
        'val_pcc': val_pcc,
        'val_ccc': val_ccc,
        'test_loss': test_loss,
        'test_rmse': test_rmse,
        'test_pcc': test_pcc,
        'test_ccc': test_ccc
    })
    
    df.to_csv(os.path.join(save_path, "center_loss.csv"), index=False)

def cal_rmse_pcc_ccc(outputs_record,y_record):
    outputs_record=np.array(outputs_record)
    y_record=np.array(y_record)
    rmse = np.sqrt(np.mean((y_record - outputs_record)**2))
    pcc=np.corrcoef(outputs_record,y_record)[0][1]
    ccc=(2.0*pcc*np.std(outputs_record)*np.std(y_record))/((np.mean(outputs_record)-np.mean(y_record))**2+np.var(outputs_record)+np.var(y_record))

    return rmse,pcc,ccc

def draw_center_loss(csv_path, save_path):

    # 读取CSV文件（请替换为实际文件路径）
    df = pd.read_csv(csv_path)

    # 获取所有不同的center
    centers = df['center'].unique()
    num_centers = len(centers)

    # 创建一个大图，包含4个子图
    fig, axes = plt.subplots(1, 4, figsize=(20, 7))  # 调整了图表宽度

    # 设置柱状图宽度
    bar_width = 0.6  # 增加了柱宽

    # 为每个center生成颜色
    colors = plt.cm.viridis(np.linspace(0, 1, num_centers))

    # 生成x轴位置
    x = np.arange(num_centers)

    # 增强可读性的标签函数 - 支持负数
    def add_labels(ax, bars, values, color_map):
        for bar, value, color in zip(bars, values, color_map):
            height = bar.get_height()
            text_color = 'black'
            
            # 根据数值正负调整标签位置
            if value >= 0:
                # 正数：放在柱子上方
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01 * max(values),
                        f'{value:.3f}', 
                        ha='center', va='bottom', 
                        fontsize=12, 
                        color=text_color, 
                        fontweight='heavy')
            else:
                # 负数：放在柱子下方
                ax.text(bar.get_x() + bar.get_width()/2., height - 0.01 * max(abs(v) for v in values),
                        f'{value:.3f}', 
                        ha='center', va='top',  # 注意这里是'top'，因为标签在柱子下方
                        fontsize=12, 
                        color=text_color, 
                        fontweight='heavy')

    # 绘制test_loss柱状图
    for i, center in enumerate(centers):
        subset = df[df['center'] == center]
        mean_loss = subset['test_loss'].mean()
        bars = axes[0].bar(x[i], mean_loss, width=bar_width, color=colors[i], 
                        label=f'{center}')
        add_labels(axes[0], bars, [mean_loss], [colors[i]])

    axes[0].set_title('测试MAE对比', fontsize=14)
    axes[0].set_ylabel('MAE损失值', fontsize=12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(centers, rotation=0, fontsize=11)  # 取消旋转，增加字体大小
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)

    # 绘制test_rmse柱状图
    for i, center in enumerate(centers):
        subset = df[df['center'] == center]
        mean_rmse = subset['test_rmse'].mean()
        bars = axes[1].bar(x[i], mean_rmse, width=bar_width, color=colors[i], 
                        label=f'{center}')
        add_labels(axes[1], bars, [mean_rmse], [colors[i]])

    axes[1].set_title('测试RMSE对比', fontsize=14)
    axes[1].set_ylabel('RMSE分数', fontsize=12)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(centers, rotation=0, fontsize=11)
    axes[1].grid(axis='y', linestyle='--', alpha=0.7)

    # 绘制test_pcc柱状图
    for i, center in enumerate(centers):
        subset = df[df['center'] == center]
        mean_ccc = subset['test_pcc'].mean()
        bars = axes[2].bar(x[i], mean_ccc, width=bar_width, color=colors[i], 
                        label=f'{center}')
        add_labels(axes[2], bars, [mean_ccc], [colors[i]])

    axes[2].set_title('测试PCC对比', fontsize=14)
    axes[2].set_ylabel('PCC分数', fontsize=12)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(centers, rotation=0, fontsize=11)
    axes[2].grid(axis='y', linestyle='--', alpha=0.7)

        # 绘制test_ccc柱状图
    for i, center in enumerate(centers):
        subset = df[df['center'] == center]
        mean_ccc = subset['test_ccc'].mean()
        bars = axes[3].bar(x[i], mean_ccc, width=bar_width, color=colors[i], 
                        label=f'{center}')
        add_labels(axes[3], bars, [mean_ccc], [colors[i]])

    axes[3].set_title('测试CCC对比', fontsize=14)
    axes[3].set_ylabel('CCC分数', fontsize=12)
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(centers, rotation=0, fontsize=11)
    axes[3].grid(axis='y', linestyle='--', alpha=0.7)

    # 调整布局，避免重叠
    plt.tight_layout()

    # 添加总标题
    plt.suptitle('不同中心的测试指标对比', fontsize=18, y=1.02)

    # 保存图表
    plt.savefig(os.path.join(save_path, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')

def pain_level_loss(save_path, centers):
    cls2_loss = [[],[]]
    cls3_loss = [[],[],[]]
    cls4_loss = [[],[],[],[]]
    cls10_loss = [[] for _ in range(10)]
    def pain2cls(pain, cls):
        if cls == 2:
            if pain <= 3:
                return 0
            else:
                return 1
        elif cls == 3:
            if pain <=3:
                return 0
            elif pain <=6:
                return 1
            else:
                return 2
        elif cls == 4:
            if pain <= 1:
                return 0
            elif pain <= 3:
                return 1
            elif pain <= 6:
                return 2
            else:
                return 3
        elif cls == 10:
            if pain <= 1:
                return 0
            elif pain <= 2:
                return 1
            elif pain <= 3:
                return 2
            elif pain <= 4:
                return 3
            elif pain <= 5:
                return 4
            elif pain <= 6:
                return 5
            elif pain <= 7:
                return 6
            elif pain <= 8:
                return 7
            elif pain <= 9:
                return 8
            else:
                return 9
            
    for center in centers:
        csv_path = os.path.join(save_path, center, "test.csv")
        df = pd.read_csv(csv_path)
        for index, row in df.iterrows():
            cls2 = pain2cls(row["label"],2)
            cls2_loss[cls2].append(row["l1_error"])
            cls3 = pain2cls(row["label"],3)
            cls3_loss[cls3].append(row["l1_error"])
            cls4 = pain2cls(row["label"],4)
            cls4_loss[cls4].append(row["l1_error"])
            cls10 = pain2cls(row["label"], 10)
            cls10_loss[cls10].append(row["l1_error"])
    
    loss = [[0 for j in range(10)] for i in range(4)]
    for i in range(2):
        loss[0][i] = sum(cls2_loss[i]) / len(cls2_loss[i])
    for i in range(3):
        loss[1][i] = sum(cls3_loss[i]) / len(cls3_loss[i])
    for i in range(4):
        loss[2][i] = sum(cls4_loss[i]) / len(cls4_loss[i])
    for i in range(10):
        if len(cls10_loss[i]) != 0:
            loss[3][i] = sum(cls10_loss[i]) / len(cls10_loss[i])

    df = pd.DataFrame(
        loss,
        index=['cls2_loss', 'cls3_loss', 'cls4_loss', 'cls10_loss'],  # 行名称
        columns=[f"level{i}" for i in range(1,11)]  # 列名称
    )
    df.to_csv(os.path.join(save_path, "cls_loss.csv"))

# 新增函数：计算cls4各分类的MAE、RMSE、PCC、CCC并生成CSV
def cal_cls4_metrics(save_path, centers):
    # 定义cls4的分类规则，与您原有函数完全一致
    def pain2cls(pain):
        if pain <= 1:
            return 0
        elif pain <= 3:
            return 1
        elif pain <= 6:
            return 2
        else:
            return 3
    
    # 初始化4个分类的存储列表，分别存储真实值、预测值、绝对误差
    cls4_data = [
        {"y": [], "pred": [], "l1_error": []},  # cls0: pain<=1
        {"y": [], "pred": [], "l1_error": []},  # cls1: 1<pain<=3
        {"y": [], "pred": [], "l1_error": []},  # cls2: 3<pain<=6
        {"y": [], "pred": [], "l1_error": []}   # cls3: pain>6
    ]
    
    # 遍历所有center，读取数据并分类
    for center in centers:
        csv_path = os.path.join(save_path, center, "test.csv")
        if not os.path.exists(csv_path):
            print(f"警告：文件 {csv_path} 不存在，跳过")
            continue
        df = pd.read_csv(csv_path)
        # 检查必要列是否存在
        required_cols = ["label", "prediction", "l1_error"]
        if not all(col in df.columns for col in required_cols):
            print(f"警告：文件 {csv_path} 缺少必要列，跳过")
            continue
        
        # 逐行分类存储数据
        for _, row in df.iterrows():
            label = row["label"]
            pred = row["prediction"]
            l1_error = row["l1_error"]
            cls_idx = pain2cls(label)
            cls4_data[cls_idx]["y"].append(label)
            cls4_data[cls_idx]["pred"].append(pred)
            cls4_data[cls_idx]["l1_error"].append(l1_error)
    
    # 计算每个分类的指标
    metrics_result = []
    cls_names = ["level1 (pain≤1)", "level2 (1<pain≤3)", "level3 (3<pain≤6)", "level4 (pain>6)"]
    for i in range(4):
        data = cls4_data[i]
        data_count = len(data["y"])
        if data_count == 0:
            # 无数据时填充NaN
            metrics_result.append({
                "分类": cls_names[i],
                "样本数量": 0,
                "MAE": np.nan,
                "RMSE": np.nan,
                "PCC": np.nan,
                "CCC": np.nan
            })
            continue
        
        # 计算各项指标
        mae = sum(data["l1_error"]) / data_count
        rmse, pcc, ccc = cal_rmse_pcc_ccc(data["pred"], data["y"])
        
        metrics_result.append({
            "分类": cls_names[i],
            "样本数量": data_count,
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "PCC": round(pcc, 6),
            "CCC": round(ccc, 6)
        })
    
    # 转换为DataFrame并保存为CSV
    df_metrics = pd.DataFrame(metrics_result)
    output_path = os.path.join(save_path, "cls4_metrics.csv")
    df_metrics.to_csv(output_path, index=False, encoding="utf-8-sig")
    
    print(f"cls4分类指标计算完成，结果已保存至：{output_path}")
    return df_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Eval')
    parser.add_argument('--save-path', type=str, default='default')
    parser.add_argument('--face-num', type=int, default=0)
    parser.add_argument('--vocal-num', type=int, default=0)
    args = parser.parse_args()

    save_path = args.save_path
    # data_info = "./dataset/data.json"
    # data_path = "./Pain_processed"
    # modal_set = ["face","vocal"]
    # num_workers = 8
    # centers = ['广州', '上海', '北京', '河南', '西安', '湖南', '安徽', '重庆', '浙江']
    # eval_set = ["train", "val", "test"]
    # eval_model(os.path.join(save_path, "checkpoint.pth.tar"), save_path, data_info, data_path, modal_set, num_workers, centers, eval_set, args)
    # draw_center_loss(os.path.join(save_path, "center_loss.csv"), save_path)
    centers = ['广州', '上海', '北京', '河南', '西安', '湖南', '安徽', '重庆', '浙江']
    # pain_level_loss(save_path, centers)
    cal_cls4_metrics(save_path, centers)