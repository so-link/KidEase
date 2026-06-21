import torch
from video_clip import VClip

from emoclip.attr_select import get_attr, get_topk_attr, plot_categorical_bar


def get_age_features(text_path, face_path):
    text_features = torch.load(text_path)
    face_dic = torch.load(face_path)
    face_train_set = face_dic["train"]
    age_dic = {"0":{}, "1-3":{}, "4-7":{}, "8+":{}}

    for age in age_dic:
        face_age_set = [item for item in face_train_set if item["age"] == age]
        age_dic[age]["painless"] = torch.stack([item["feature"] for item in face_age_set if item["pain_score"] <= 3])
        age_dic[age]["pain"] = torch.stack([item["feature"] for item in face_age_set if item["pain_score"] > 3])

    return text_features, age_dic

if __name__ == "__main__":
    model = VClip()
    model = torch.nn.DataParallel(model)
    pre_trained_dict = torch.load("your_save_path/downstream.pth")
    model.load_state_dict(pre_trained_dict)
    model = model.module
    model.eval()

    text_path = "your_save_path/text_features.pt"
    face_path = "your_save_path/face_features.pt"
    text_features, age_dic = get_age_features(text_path, face_path)
    age_list = ["0", "1-3", "4-7", "8+"]
    age_set = [[age] for age in age_list]
    best_set = None
    best_attr = None
    max_set_dis = 0

    while len(age_set) > 1:
        print(f"当前年龄划分：{age_set}")
        # 初始化距离矩阵
        dis_list = [[0 for _ in range(len(age_set))] for _ in range(len(age_set))]
        for i in range(len(age_set)):
            for j in range(i+1, len(age_set)):
                if i != j:
                    # 计算各age_set两两之间的距离
                    age1_features = torch.cat([age_dic[age]["pain"] for age in age_set[i]]).squeeze()
                    age2_features = torch.cat([age_dic[age]["pain"] for age in age_set[j]]).squeeze()

                    attrs_dic = get_attr(model, text_features, age1_features, age2_features, des=[str(age_set[i]), str(age_set[j])])
                    topk_text, topk_dis, topk_cls = get_topk_attr(attrs_dic, des=[str(age_set[i]), str(age_set[j])])
                    plot_categorical_bar(topk_text, topk_dis, topk_cls, save_path=f"your_save_path/{str(age_set[i])}&{str(age_set[j])}.png",title="前10个年龄属性区分度",x_label="text", y_label="dis", color_map={str(age_set[i]):"#5774aa", str(age_set[j]):"#e09063"})
                    mean_dis = sum([item["wasserstein"] for item in attrs_dic]) / len(attrs_dic)
                    dis_list[i][j] = mean_dis
                    dis_list[j][i] = mean_dis
        for i in range(len(dis_list)):
            print(dis_list[i])

        # 合并最小距离的age并获取各集合距离的均值
        min_dis = 10000
        all_dis = []
        for i in range(len(age_set)):
            for j in range(i+1, len(age_set)):
                if dis_list[i][j] < min_dis:
                    min_i = i
                    min_j = j
                    min_dis = dis_list[i][j]
                all_dis.append(dis_list[i][j])
        
        # 取均值最大值作为最佳划分的挑选依据
        mean_set_dis = sum(all_dis) / len(all_dis)
        if mean_set_dis > max_set_dis:
            max_set_dis = mean_set_dis
            best_set = age_set
        print(f"划分值:{mean_set_dis}")

        print(f"合并{age_set[min_i], age_set[min_j]}")

        new_age_set = []
        for i in range(len(age_set)):
            if i == min_j:
                continue
            elif i == min_i:
                new_age_set.append(age_set[min_i]+age_set[min_j])
            else:
                new_age_set.append(age_set[i])
        age_set = new_age_set

    print(f"最佳划分为{best_set}")
    print(f"{best_set[0]}属性")
    for i, attr in enumerate(attrs_dic):
        if attr['bias_label'] == str(best_set[0]):
            print(f"{attr['text']}")
    print(f"{best_set[1]}属性")
    for i, attr in enumerate(attrs_dic):
        if attr['bias_label'] == str(best_set[1]):
            print(f"{attr['text']}")