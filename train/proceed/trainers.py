from __future__ import print_function, absolute_import
import random
from utils.meters import AverageMeter
import torch
import torch.nn as nn
from tqdm import tqdm
import torch.distributed as dist
import torch.nn.functional as F
import torchvision
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import os
from .feature_visual import tsne_feat_y, tsne_feat_cluster, tsne_feat_protype
import numpy as np
from sklearn.cluster import KMeans
from .loss import weighted_mse_loss, weighted_l1_loss, moe_aux_loss

# Single Modality Trainer
class Trainer(object):
    def __init__(self, model, gpu_id, tb_path, is_mp):
        super(Trainer, self).__init__()
        self.model = model
        # self.ex_MSELoss = nn.MSELoss()
        # self.ex_L1Loss = nn.L1Loss()
        self.MSELoss = weighted_mse_loss
        self.L1Loss = weighted_l1_loss
        # self.MSELoss = nn.MSELoss()
        # self.L1Loss = nn.L1Loss()
        self.gpu_id = gpu_id
        self.is_mp = is_mp
        if self.gpu_id == 0:
            self.writer = SummaryWriter(tb_path)

    def train_one_epoch(self, epoch, data_loader, optimizer):
        self.model.train()
        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        train_iters = len(data_loader)
        if self.gpu_id == 0:
            bar = tqdm(total=train_iters, desc=f"Training epoch: {epoch}")
        # for inputs in data_loader:
        for inputs, labels, weights, info in data_loader:
            for key in inputs:
                if key == "vocal_new":
                    inputs[key] = inputs[key].cuda()
                else:
                    inputs[key] = [i.cuda() for i in inputs[key]]
            labels = labels.unsqueeze(1).cuda()
            weights = weights.unsqueeze(1).cuda()
            bs = labels.shape[0]
            
            # forward
            logits = self.model(inputs)
            loss_mse = self.MSELoss(logits, labels, weights)
            loss_l1 = self.L1Loss(logits, labels, weights)

            optimizer.zero_grad()
            loss = loss_mse + loss_l1
            loss.backward()
            optimizer.step()

            losses_mse.update(loss_mse.item(), bs)
            losses_l1.update(loss_l1.item(), bs)

            # aggregate metric from different process
            ag_loss_mse = self._aggregate(losses_mse)
            ag_loss_l1 = self._aggregate(losses_l1)

            if self.gpu_id == 0:
                bar.set_postfix({'MSE ': ag_loss_mse, 'L1 ' : ag_loss_l1})
                bar.update(1)

        if self.gpu_id == 0:
            bar.close()
            print('Epoch: [{}] : Loss_MSE {:.3f} Loss_L1 {:.3f}'.format(epoch, ag_loss_mse, ag_loss_l1))
            self.writer.add_scalars('Loss_MSE', {"train": ag_loss_mse}, epoch)
            self.writer.add_scalars('Loss_L1', {"train": ag_loss_l1}, epoch)

    def _forward(self, inputs):
        return self.model(inputs)
    
    def _aggregate(self, metric):
        metric_tensor = torch.tensor(metric.sum).cuda(self.gpu_id)
        cnt_tensor = torch.tensor(metric.count).cuda(self.gpu_id)
        
        if self.is_mp:
            # all_reduce 将所有进程的 tensor 进行累加
            dist.all_reduce(metric_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(cnt_tensor, op=dist.ReduceOp.SUM)

        # 汇总全局的metric
        global_metric = metric_tensor.item()/cnt_tensor.item()
        
        return global_metric

    def _parse_data(self, inputs, is_time):
        if len(inputs[1]) > 0:
            face, voice, ratio, labels = inputs
            data = [face, voice]
            labels = labels.float() # 从文件读入默认变成了double
            labels = labels.unsqueeze(1) # 设计维度一致，方便计算loss
            return data, ratio.cuda(), labels.cuda()

        data,_, ratio, labels = inputs
        labels = labels.float() 
        labels = labels.unsqueeze(1)
        if is_time:
                return data, ratio.cuda(), labels.cuda()
        return data.cuda(), ratio.cuda(), labels.cuda()


class MoeTrainer(object):
    def __init__(self, moe_num, save_path):
        super(MoeTrainer, self).__init__()
        self.moe_num = moe_num
        self.save_path = save_path

    # 获取backbone的特征并可视化
    def get_feature(self, backbone, data_loader):
        feature_path = os.path.join(self.save_path, "raw_feature.pt")
        if os.path.exists(feature_path):
            print(f"{feature_path}已存在，加载特征中")
            feature_dic = torch.load(feature_path)
        else:
            backbone.eval()
            feature_dic = {}
            feat_list = []
            y_list = []
            bar = tqdm(total=len(data_loader), desc=f"Get feature")
            for inputs, labels, info in data_loader:
                for key in inputs:
                    inputs[key] = [i.cuda() for i in inputs[key]]
                with torch.no_grad():
                    feat = backbone.get_feature(inputs)
                feat = feat.cpu().squeeze(0)
                y = labels.cpu()
                feature_dic[info[0]["name"]] = feat
                feat_list.append(feat)
                y_list.append(y)
                del inputs  # 删除整个inputs字典
                torch.cuda.empty_cache()  # 清理未使用的GPU显存

                bar.update(1)
            bar.close()
            torch.save(feature_dic, feature_path)
            feat_list = torch.stack(feat_list).detach().numpy()
            y_list = torch.stack(y_list).detach().numpy()
            tsne_feat_y(feat_list, y_list, self.save_path)

        return feature_dic
    
    # 对特征进行聚类
    def train_cluster(self, epoch_size, feature_dic, cluster, optimizer, cluster_type="default"):
        cluster_path = os.path.join(self.save_path, "cluster_result.pt")
        if os.path.exists(cluster_path):
            print(f"{cluster_path}已存在，加载聚类结果中")
            group_best = torch.load(cluster_path, weights_only=False)

        else:
            # 使用kmeans进行聚类
            if cluster_type == "kmeans":
                print("Kmeans 聚类中...")
                cluster_ml=KMeans(n_clusters=self.moe_num)
                feature_list = [feature_dic[key] for key in feature_dic]
                feature_list = torch.stack(feature_list)
                cluster_labels=cluster_ml.fit(feature_list).labels_
                group_best = {}
                for i, key in enumerate(feature_dic):
                    group_best[key] = cluster_labels[i]
                torch.save(group_best, cluster_path)
            else:
                cluster.train()

                # 随机挑n个点作为聚簇的初始中心
                selected = random.sample(list(feature_dic.keys()), self.moe_num)
                rand_fea_list=[feature_dic[name] for name in selected]

                with torch.no_grad():   
                    new_para=cluster.state_dict()
                    new_para['fc1.weight']=torch.stack(rand_fea_list).cuda()
                    cluster.load_state_dict(new_para)

                bar = tqdm(total=epoch_size, desc="cluster_space")
                loss_best=1e5
                group_best = {}
                cluster_num_best = []
                min_num = len(feature_dic) // 100 # 多专家的最小样本子集数量设置为总数的1/100，防止收敛到某个专家的样本数过少或为0

                # 遍历特征，对中心进行推拉，找到最佳聚类结果
                for epoch in range(epoch_size):
                    optimizer.zero_grad()
                    center = cluster()
                    group = {}
                    loss_list = []
                    feat_list = [[] for i in range(self.moe_num)]

                    for key in feature_dic:
                        fea = feature_dic[key].cuda()
                        gussian_distance=[]
                        for k in range(self.moe_num):
                            eu_distance = -1*torch.norm(fea - center[0][k]) #计算第k（k=0或1）个中心center[0][k]和当前第i个特征fea的负的欧式距离
                            gussian_distance.append(torch.exp(eu_distance)) #gussian_distance越大，距离越小
                        maxn_k=torch.argmax(torch.stack(gussian_distance)).item()
                        # 确定当前特征属于哪一类，取最近的中心
                        group[key] = maxn_k
                        feat_list[maxn_k].append(fea)

                    # 同类中心拉近，异类中心推远
                    for k in range(self.moe_num):
                            dists=[]
                            for i in range(len(feat_list[k])):
                                dist_k=-torch.log(torch.exp(-torch.norm(feat_list[k][i]-center[0][k])))
                                for kk in range(self.moe_num):
                                    if kk!=k:
                                        dist_k+=-torch.log(1.0-torch.exp(-torch.norm(feat_list[k][i]-center[0][kk])))
                                dists.append(dist_k)
                            loss_list.append(torch.stack(dists).mean(axis=0,keepdim=False))

                    # 计算聚类距离损失，更新中心点参数
                    loss = torch.stack(loss_list).mean(axis=0,keepdim=False)
                    loss.backward()
                    optimizer.step()
                    
                    # 保存最佳聚类结果
                    if loss.item() < loss_best:
                        cluster_num = [0 for i in range(self.moe_num)]
                        for key in group:
                            cluster_num[group[key]] += 1
                        if min(cluster_num) < min_num:
                            print("已收敛到专家最小子集数，提前停止聚类")
                            break
                        else:
                            loss_best=loss.item()
                            group_best=group
                            cluster_num_best = cluster_num
                            torch.save(group_best, cluster_path)

                    bar.set_postfix(**{'Loss': loss.cpu().item(), 'Best_Loss': loss_best})
                    bar.update(1)
                print(f"聚类完成，best_loss:{loss_best}，各专家分配到的样本数为{cluster_num_best}")
                bar.close()

            # 作图
            feat_list = []
            cluster_list = []
            for key in feature_dic:
                feat_list.append(feature_dic[key])
                cluster_list.append(group_best[key])
            feat_list = torch.stack(feat_list).detach().numpy()
            tsne_feat_cluster(feat_list, cluster_list, self.save_path)

        return group_best
    
    # 训练高斯分布的原型空间
    def train_protype(self, epoch_size, data_loader, feature_dic, cluster_result, protype, optimizer):
        protype_path = os.path.join(self.save_path, "protype.pt")
        if os.path.exists(protype_path):
            print(f"{protype_path}已存在，加载原型模型中")
            protype_dic = torch.load(protype_path)
        
        else:
            protype.train()

            # 利用特征空间的中心来初始化原型空间的中心
            feat_list = [[] for i in range(self.moe_num)]
            for key in feature_dic:
                feat_list[cluster_result[key]].append(feature_dic[key])
            center_list = []
            for k in range(self.moe_num):
                center_list.append(torch.stack(feat_list[k]).mean(axis=0))
            center_tensor = torch.stack(center_list)
            with torch.no_grad():
                new_para=protype.state_dict()
                new_para['fc2.weight']=protype(center_tensor.cuda())[0]
                protype.load_state_dict(new_para)

            best_loss=1e5
            center_list = [[]for i in range(self.moe_num)]
            std_list = [[]for i in range(self.moe_num)]
            best_feat_dic = {}
            # 对同类样本拉近，异类推远，形成高斯分布原型空间
            for epoch in range(epoch_size):
                bar = tqdm(total=len(data_loader), desc=f"protype train epoch {epoch}")
                loss_counter = AverageMeter()
                feat_list = [[] for i in range(self.moe_num)]
                feat_dic = {}
                for inputs, labels, info in data_loader:
                    name = info[0]['name']
                    model_id = cluster_result[name]
                    feat = feature_dic[name].cuda()
                    loss = 0.0
                    optimizer.zero_grad()

                    pro_feat, center = protype(feat)
                    feat_list[model_id].append(pro_feat.cpu().squeeze(0))
                    feat_dic[name] = pro_feat.cpu().squeeze(0)

                    for k in range(self.moe_num):
                        eu_distance = -1*torch.norm(pro_feat - center[0][k]) #计算第k（k=0或1）个中心center[0][k]和当前第i个特征fea的负的欧式距离
                        gussian_distance=torch.exp(eu_distance) #gussian_distance越大，距离越小
                        if k==model_id:
                            loss+=-torch.log(gussian_distance)
                        else:
                            loss+=-torch.log(1-gussian_distance)

                    loss.backward()
                    optimizer.step()
                    loss_counter.update(loss.item())
                    bar.set_postfix(**{'loss':loss_counter.avg})
                    bar.update(1)
                bar.close()

                if loss_counter.avg<=best_loss:
                    best_loss = loss_counter.avg
                    inf=1e-15
                    for i in range(self.moe_num):
                        center_list[i]=torch.stack(feat_list[i]).mean(axis=0,keepdim=False)
                        std_list[i]=torch.std(torch.stack(feat_list[i]),axis=0)+inf
                    protype_dic = {
                        'centerList':center_list,
                        'stdList':std_list,
                        'protype':protype.state_dict()
                    }
                    best_feat_dic = feat_dic
                    torch.save(protype_dic,os.path.join(self.save_path,'protype.pt'))
            
            print(f"原型空间训练完成，best_loss:{best_loss}")

            # 作图
            feat_list = []
            cluster_labels = []
            for key in best_feat_dic:
                feat_list.append(best_feat_dic[key])
                cluster_labels.append(cluster_result[key])
            feat_list = torch.stack(feat_list).detach().numpy()
            tsne_feat_protype(feat_list, cluster_labels,self.save_path)

        # 加载模型，后续会用到
        protype.load_state_dict(protype_dic["protype"])
        protype_dic["protype"] = protype
        protype_dic["centerList"] = [center.cuda() for center in protype_dic["centerList"]]
        protype_dic["stdList"] = [std.cuda() for std in protype_dic["stdList"]]
        return protype_dic
    
    # 获取多专家的评分范围
    def get_experts_bound(self, data_loader, cluster_result, noise_num=3):
        self.experts_bound = [[0.0, 1.0] for i in range(self.moe_num)]
        experts_dist = [[0 for k in range(10)] for i in range(self.moe_num)]
        bar = tqdm(total=len(data_loader), desc=f"Getting Experts Bound...")
        for i in range(len(data_loader.dataset)):
            input, label, info = data_loader.dataset.__getitem__(i)
            name = info['name']
            model_id = cluster_result[name]
            experts_dist[model_id][int(label*10)] += 1
            bar.update(1)
        bar.close()
        for i in range(self.moe_num):
            experts_dist[i] = [0 if num <= noise_num else num for num in experts_dist[i]]
            min_bound = 10
            max_bound = 0
            for k in range(10):
                if experts_dist[i][k] > 0:
                    if k < min_bound:
                        min_bound = k
                    if k + 1 > max_bound:
                        max_bound = k + 1
            self.experts_bound[i][0] = min_bound / 10
            self.experts_bound[i][1] = max_bound / 10

            print(f"e{i} -> [{min_bound},{max_bound}]")
        
    
    # 训练多专家
    def train_experts(self, epoch_size, train_loader, val_loader, backbone, cluster_result, protype_dic, experts, optimizers):
        protype = protype_dic["protype"]
        protype.eval()
        backbone.eval()
        MSELoss = nn.MSELoss()
        L1Loss = nn.L1Loss()
        best_loss = 1e5
        best_experts_loss = [1e5 for i in range(self.moe_num)]

        for epoch in range(epoch_size):
            for model in experts:
                set_module_mode(model)
            
            torch.cuda.empty_cache()
            bar = tqdm(total=len(train_loader), desc=f"Training epoch: {epoch}")
            experts_mseloss = [AverageMeter() for i in range(self.moe_num)]
            experts_l1loss = [AverageMeter() for i in range(self.moe_num)]

            # 根据聚类结果，分配不同样本到不同专家进行优化
            for inputs, labels, info in train_loader:
                for key in inputs:
                    inputs[key] = [i.cuda() for i in inputs[key]]
                name = info[0]['name']
                model_id = cluster_result[name]
                labels = labels.unsqueeze(1).cuda()

                optimizers[model_id].zero_grad()
                outputs = experts[model_id](inputs)
                loss_mse = MSELoss(outputs, labels)
                loss_l1 = L1Loss(outputs, labels)
                experts_mseloss[model_id].update(loss_mse.item())
                experts_l1loss[model_id].update(loss_l1.item())

                loss = loss_mse + loss_l1

                loss.backward()
                optimizers[model_id].step()
                showdic={}
                for i in range(self.moe_num):
                    showdic[f"expert{i}"]='mse:{:.3f},l1:{:.3f}'.format(experts_mseloss[i].avg, experts_l1loss[i].avg)
                
                bar.set_postfix(**showdic)
                bar.update(1)
            bar.close()

            # 推理过程，多个专家参与，基于与聚类中心的高斯距离的权重来整合多专家输出
            for model in experts:
                model.eval()

            with torch.no_grad():
                bar = tqdm(total=len(val_loader), desc=f"Valing epoch: {epoch}")
                val_mseloss = AverageMeter()
                val_l1loss = AverageMeter()

                for inputs, labels, info in val_loader:
                    for key in inputs:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                    labels = labels.unsqueeze(1).cuda()
                    feat = backbone.get_feature(inputs)
                    outputs_list = [model(inputs) for model in experts]
                    weights,expert_id = protype.whichCluster(feat, protype_dic["centerList"], protype_dic["stdList"])
                    outputs=0
                    for i in range(self.moe_num):
                        outputs+=weights[i]*outputs_list[i]

                    loss_mse = MSELoss(outputs, labels)
                    loss_l1 = L1Loss(outputs, labels)

                    val_mseloss.update(loss_mse.item())
                    val_l1loss.update(loss_l1.item())

                    bar.set_postfix(**{'mse':'{:.3f}'.format(val_mseloss.avg),'l1':'{:.3f}'.format(val_l1loss.avg)})
                    bar.update(1)
                bar.close()
            
            is_best = False
            if val_l1loss.avg < best_loss:
                best_loss = val_l1loss.avg
                is_best = True
                experts_list = [model.state_dict() for model in experts]
                experts_dic = {
                    'expertsList': experts_list,
                    'backbone': backbone.state_dict(),
                    'protype': protype.state_dict(),
                    'centerList': protype_dic["centerList"],
                    'stdList': protype_dic["stdList"],
                    'best_loss': best_loss
                }
                torch.save(experts_dic, os.path.join(self.save_path, "checkpoint.pth.tar"))
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                    format(epoch, val_l1loss.avg, best_loss, ' *' if is_best else ''))

class FusionMoeTrainer(object):
    def __init__(self, model, save_path):
        super().__init__()
        self.model = model
        self.moe_num = model.moe_num
        self.save_path = save_path
        self.feature_dic = {}
        self.cluster_result = {}

    # 获取backbone的特征并可视化
    def get_feature(self, data_loader):
        feature_path = os.path.join(self.save_path, "raw_feature.pt")
        if os.path.exists(feature_path):
            print(f"{feature_path}已存在，加载特征中")
            self.feature_dic = torch.load(feature_path)
        else:
            self.model.face_backbone.eval()
            self.model.vocal_backbone.eval()
            feat_list = []
            y_list = []
            bar = tqdm(total=len(data_loader), desc=f"Get feature")
            for inputs, labels, info in data_loader:
                for key in inputs:
                    inputs[key] = [i.cuda() for i in inputs[key]]
                with torch.no_grad():
                    feat = self.model.get_backbone_feature(inputs)
                feat = feat.cpu().squeeze(0)
                y = labels.cpu()
                self.feature_dic[info[0]["name"]] = feat
                feat_list.append(feat)
                y_list.append(y)
                del inputs  # 删除整个inputs字典
                torch.cuda.empty_cache()  # 清理未使用的GPU显存

                bar.update(1)
            bar.close()
            torch.save(self.feature_dic, feature_path)
            feat_list = torch.stack(feat_list).detach().numpy()
            y_list = torch.stack(y_list).detach().numpy()
            tsne_feat_y(feat_list, y_list, self.save_path)
    
    # 对特征进行聚类
    def train_cluster(self, epoch_size, cluster, optimizer, cluster_type="default"):
        cluster_path = os.path.join(self.save_path, "cluster_result.pt")
        if os.path.exists(cluster_path):
            print(f"{cluster_path}已存在，加载聚类结果中")
            self.cluster_result = torch.load(cluster_path, weights_only=False)

        else:
            # 使用kmeans进行聚类
            if cluster_type == "kmeans":
                print("Kmeans 聚类中...")
                cluster_ml=KMeans(n_clusters=self.moe_num)
                feature_list = [self.feature_dic[key] for key in self.feature_dic]
                feature_list = torch.stack(feature_list)
                cluster_labels=cluster_ml.fit(feature_list).labels_

                for i, key in enumerate(self.feature_dic):
                    self.cluster_result[key] = cluster_labels[i]
                torch.save(self.cluster_result, cluster_path)
            else:
                cluster.train()

                # 随机挑n个点作为聚簇的初始中心
                selected = random.sample(list(self.feature_dic.keys()), self.moe_num)
                rand_fea_list=[self.feature_dic[name] for name in selected]

                with torch.no_grad():   
                    new_para=cluster.state_dict()
                    new_para['fc1.weight']=torch.stack(rand_fea_list).cuda()
                    cluster.load_state_dict(new_para)

                bar = tqdm(total=epoch_size, desc="cluster_space")
                loss_best=1e5
                cluster_num_best = []
                min_num = len(self.feature_dic) // 100 # 多专家的最小样本子集数量设置为总数的1/100，防止收敛到某个专家的样本数过少或为0

                # 遍历特征，对中心进行推拉，找到最佳聚类结果
                for epoch in range(epoch_size):
                    optimizer.zero_grad()
                    center = cluster()
                    group = {}
                    loss_list = []
                    feat_list = [[] for i in range(self.moe_num)]

                    for key in self.feature_dic:
                        fea = self.feature_dic[key].cuda()
                        gussian_distance=[]
                        for k in range(self.moe_num):
                            eu_distance = -1*torch.norm(fea - center[0][k]) #计算第k（k=0或1）个中心center[0][k]和当前第i个特征fea的负的欧式距离
                            gussian_distance.append(torch.exp(eu_distance)) #gussian_distance越大，距离越小
                        maxn_k=torch.argmax(torch.stack(gussian_distance)).item()
                        # 确定当前特征属于哪一类，取最近的中心
                        group[key] = maxn_k
                        feat_list[maxn_k].append(fea)

                    # 同类中心拉近，异类中心推远
                    for k in range(self.moe_num):
                            dists=[]
                            for i in range(len(feat_list[k])):
                                dist_k=-torch.log(torch.exp(-torch.norm(feat_list[k][i]-center[0][k])))
                                for kk in range(self.moe_num):
                                    if kk!=k:
                                        dist_k+=-torch.log(1.0-torch.exp(-torch.norm(feat_list[k][i]-center[0][kk])))
                                dists.append(dist_k)
                            loss_list.append(torch.stack(dists).mean(axis=0,keepdim=False))

                    # 计算聚类距离损失，更新中心点参数
                    loss = torch.stack(loss_list).mean(axis=0,keepdim=False)
                    loss.backward()
                    optimizer.step()
                    
                    # 保存最佳聚类结果
                    if loss.item() < loss_best:
                        cluster_num = [0 for i in range(self.moe_num)]
                        for key in group:
                            cluster_num[group[key]] += 1
                        if min(cluster_num) < min_num:
                            print("已收敛到专家最小子集数，提前停止聚类")
                            break
                        else:
                            loss_best=loss.item()
                            self.cluster_result=group
                            cluster_num_best = cluster_num
                            torch.save(self.cluster_result, cluster_path)

                    bar.set_postfix(**{'Loss': loss.cpu().item(), 'Best_Loss': loss_best})
                    bar.update(1)
                print(f"聚类完成，best_loss:{loss_best}，各专家分配到的样本数为{cluster_num_best}")
                bar.close()

            # 作图
            feat_list = []
            cluster_list = []
            for key in self.feature_dic:
                feat_list.append(self.feature_dic[key])
                cluster_list.append(self.cluster_result[key])
            feat_list = torch.stack(feat_list).detach().numpy()
            tsne_feat_cluster(feat_list, cluster_list, self.save_path)
    
    # 训练高斯分布的原型空间
    def train_protype(self, epoch_size, data_loader, optimizer):
        self.model.protype.train()

        # 利用特征空间的中心来初始化原型空间的中心
        feat_list = [[] for i in range(self.moe_num)]
        for key in self.feature_dic:
            feat_list[self.cluster_result[key]].append(self.feature_dic[key])
        center_list = []
        for k in range(self.moe_num):
            center_list.append(torch.stack(feat_list[k]).mean(axis=0))
        center_tensor = torch.stack(center_list)
        self.model.init_protype(center_tensor)

        best_loss=1e5
        center_list = [[]for i in range(self.moe_num)]
        std_list = [[]for i in range(self.moe_num)]
        best_feat_dic = {}
        # 对同类样本拉近，异类推远，形成高斯分布原型空间
        for epoch in range(epoch_size):
            bar = tqdm(total=len(data_loader), desc=f"protype train epoch {epoch}")
            loss_counter = AverageMeter()
            feat_list = [[] for i in range(self.moe_num)]
            feat_dic = {}
            for inputs, labels, info in data_loader:
                name = info[0]['name']
                model_id = self.cluster_result[name]
                feat = self.feature_dic[name].cuda()
                loss = 0.0
                optimizer.zero_grad()

                pro_feat, center = self.model.protype(feat)
                feat_list[model_id].append(pro_feat.cpu().squeeze(0))
                feat_dic[name] = pro_feat.cpu().squeeze(0)

                for k in range(self.moe_num):
                    eu_distance = -1*torch.norm(pro_feat - center[0][k]) #计算第k（k=0或1）个中心center[0][k]和当前第i个特征fea的负的欧式距离
                    gussian_distance=torch.exp(eu_distance) #gussian_distance越大，距离越小
                    if k==model_id:
                        loss+=-torch.log(gussian_distance)
                    else:
                        loss+=-torch.log(1-gussian_distance)

                loss.backward()
                optimizer.step()
                loss_counter.update(loss.item())
                bar.set_postfix(**{'loss':loss_counter.avg})
                bar.update(1)
            bar.close()

            if loss_counter.avg<=best_loss:
                best_loss = loss_counter.avg
                inf=1e-15
                for i in range(self.moe_num):
                    center_list[i]=torch.stack(feat_list[i]).mean(axis=0,keepdim=False)
                    std_list[i]=torch.std(torch.stack(feat_list[i]),axis=0)+inf
                protype_dic = {
                    'centerList':center_list,
                    'stdList':std_list,
                    'protype':self.model.protype.state_dict()
                }
                best_feat_dic = feat_dic
        
        print(f"原型空间训练完成，best_loss:{best_loss}")

        # 作图
        feat_list = []
        cluster_labels = []
        for key in best_feat_dic:
            feat_list.append(best_feat_dic[key])
            cluster_labels.append(self.cluster_result[key])
        feat_list = torch.stack(feat_list).detach().numpy()
        tsne_feat_protype(feat_list, cluster_labels,self.save_path)

        # 加载最佳原型
        self.model.protype.load_state_dict(protype_dic["protype"])
        self.model.center_list = [center.cuda() for center in protype_dic["centerList"]]
        self.model.std_list = [std.cuda() for std in protype_dic["stdList"]]
    
    # 训练多专家
    def train_experts(self, epoch_size, train_loader, val_loader, optimizers):
        self.model.face_backbone.eval()
        self.model.vocal_backbone.eval()
        self.model.protype.eval()

        MSELoss = nn.MSELoss()
        L1Loss = nn.L1Loss()
        best_loss = 1e5

        for epoch in range(epoch_size):
            for expert in self.model.experts_list:
                expert.train()
            
            torch.cuda.empty_cache()
            bar = tqdm(total=len(train_loader), desc=f"Training epoch: {epoch}")
            experts_mseloss = [AverageMeter() for i in range(self.moe_num)]
            experts_l1loss = [AverageMeter() for i in range(self.moe_num)]

            # 根据聚类结果，分配不同样本到不同专家进行优化
            for inputs, labels, info in train_loader:
                for key in inputs:
                    inputs[key] = [i.cuda() for i in inputs[key]]
                name = info[0]['name']
                model_id = self.cluster_result[name]
                labels = labels.unsqueeze(1).cuda()

                optimizers[model_id].zero_grad()
                outputs = self.model.expert_forward(model_id, inputs)
                loss_mse = MSELoss(outputs, labels)
                loss_l1 = L1Loss(outputs, labels)
                experts_mseloss[model_id].update(loss_mse.item())
                experts_l1loss[model_id].update(loss_l1.item())

                loss = loss_mse + loss_l1

                loss.backward()
                optimizers[model_id].step()
                showdic={}
                for i in range(self.moe_num):
                    showdic[f"expert{i}"]='mse:{:.3f},l1:{:.3f}'.format(experts_mseloss[i].avg, experts_l1loss[i].avg)
                
                bar.set_postfix(**showdic)
                bar.update(1)
            bar.close()
            print(showdic)

            # 推理过程，多个专家参与，基于与聚类中心的高斯距离的权重来整合多专家输出
            for expert in self.model.experts_list:
                expert.eval()

            with torch.no_grad():
                bar = tqdm(total=len(val_loader), desc=f"Valing epoch: {epoch}")
                val_mseloss = AverageMeter()
                val_l1loss = AverageMeter()

                for inputs, labels, info in val_loader:
                    for key in inputs:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                    labels = labels.unsqueeze(1).cuda()
                    outputs = self.model(inputs)

                    loss_mse = MSELoss(outputs, labels)
                    loss_l1 = L1Loss(outputs, labels)

                    val_mseloss.update(loss_mse.item())
                    val_l1loss.update(loss_l1.item())

                    bar.set_postfix(**{'mse':'{:.3f}'.format(val_mseloss.avg),'l1':'{:.3f}'.format(val_l1loss.avg)})
                    bar.update(1)
                bar.close()
            
            is_best = False
            if val_l1loss.avg < best_loss:
                best_loss = val_l1loss.avg
                is_best = True
                state_dict = {
                    'state_dict': self.model.state_dict(),
                    'epoch': epoch,
                    'best_loss': best_loss
                }
                torch.save(state_dict, os.path.join(self.save_path, "checkpoint.pth.tar"))
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                    format(epoch, val_l1loss.avg, best_loss, ' *' if is_best else ''))
            
class FusionTrainer(object):
    def __init__(self, model, save_path):
        super().__init__()
        self.model = model
        self.moe_num = model.moe_num
        self.save_path = save_path

        # 训练多专家
    def train_experts(self, epoch_size, train_loader, val_loader, optimizers):
        MSELoss = nn.MSELoss()
        L1Loss = nn.L1Loss()
        best_loss = 1e5

        for epoch in range(epoch_size):
            self.model.train()
            
            torch.cuda.empty_cache()
            bar = tqdm(total=len(train_loader), desc=f"Training epoch: {epoch}")
            experts_mseloss = [AverageMeter() for i in range(self.moe_num)]
            experts_l1loss = [AverageMeter() for i in range(self.moe_num)]

            # 分配不同样本到不同专家进行优化
            for inputs, labels, info in train_loader:
                for key in inputs:
                    inputs[key] = [i.cuda() for i in inputs[key]]
                labels = labels.unsqueeze(1).cuda()
                outputs, model_id = self.model(inputs)
                optimizers[model_id].zero_grad()
                loss_mse = MSELoss(outputs, labels)
                loss_l1 = L1Loss(outputs, labels)
                experts_mseloss[model_id].update(loss_mse.item())
                experts_l1loss[model_id].update(loss_l1.item())

                loss = loss_mse + loss_l1

                loss.backward()
                optimizers[model_id].step()
                showdic={}
                for i in range(self.moe_num):
                    showdic[f"expert{i}"]='mse:{:.3f},l1:{:.3f}'.format(experts_mseloss[i].avg, experts_l1loss[i].avg)
                
                bar.set_postfix(**showdic)
                bar.update(1)
            bar.close()
            print(showdic)

            self.model.eval()

            with torch.no_grad():
                bar = tqdm(total=len(val_loader), desc=f"Valing epoch: {epoch}")
                val_mseloss = AverageMeter()
                val_l1loss = AverageMeter()

                for inputs, labels, info in val_loader:
                    for key in inputs:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                    labels = labels.unsqueeze(1).cuda()
                    outputs,_ = self.model(inputs)

                    loss_mse = MSELoss(outputs, labels)
                    loss_l1 = L1Loss(outputs, labels)

                    val_mseloss.update(loss_mse.item())
                    val_l1loss.update(loss_l1.item())

                    bar.set_postfix(**{'mse':'{:.3f}'.format(val_mseloss.avg),'l1':'{:.3f}'.format(val_l1loss.avg)})
                    bar.update(1)
                bar.close()
            
            is_best = False
            if val_l1loss.avg < best_loss:
                best_loss = val_l1loss.avg
                is_best = True
                state_dict = {
                    'state_dict': self.model.state_dict(),
                    'epoch': epoch,
                    'best_loss': best_loss
                }
                torch.save(state_dict, os.path.join(self.save_path, "checkpoint.pth.tar"))
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                    format(epoch, val_l1loss.avg, best_loss, ' *' if is_best else ''))
            
class Fusion_Moe_Top1_Trainer(object):
    def __init__(self, model, save_path):
        super().__init__()
        self.model = model
        self.face_moe = model.face_moe
        self.vocal_moe = model.vocal_moe
        self.save_path = save_path

        # 训练多专家
    def train_experts(self, epoch_size, train_loader, val_loader, optimizers):
        MSELoss = nn.MSELoss()
        L1Loss = nn.L1Loss()
        best_loss = 1e5

        for epoch in range(epoch_size):
            self.model.train()
            
            torch.cuda.empty_cache()
            bar = tqdm(total=len(train_loader), desc=f"Training epoch: {epoch}")
            experts_mseloss = [[AverageMeter() for j in range(self.vocal_moe)] for i in range(self.face_moe)]
            experts_l1loss = [[AverageMeter() for j in range(self.vocal_moe)] for i in range(self.face_moe)]

            # 分配不同样本到不同专家进行优化
            for inputs, labels, info in train_loader:
                for key in inputs:
                    inputs[key] = [i.cuda() for i in inputs[key]]
                labels = labels.unsqueeze(1).cuda()
                outputs, face_id, vocal_id = self.model(inputs)
                optimizers[face_id][vocal_id].zero_grad()
                loss_mse = MSELoss(outputs, labels)
                loss_l1 = L1Loss(outputs, labels)
                experts_mseloss[face_id][vocal_id].update(loss_mse.item())
                experts_l1loss[face_id][vocal_id].update(loss_l1.item())

                loss = loss_mse + loss_l1

                loss.backward()
                optimizers[face_id][vocal_id].step()
                showdic={}
                for i in range(self.face_moe):
                    for j in range(self.vocal_moe):
                        showdic[f"e{i}{j}"]='mse:{:.3f},l1:{:.3f}'.format(experts_mseloss[i][j].avg, experts_l1loss[i][j].avg)
                
                bar.set_postfix(**showdic)
                bar.update(1)
            bar.close()
            print(showdic)

            self.model.eval()

            with torch.no_grad():
                bar = tqdm(total=len(val_loader), desc=f"Valing epoch: {epoch}")
                val_mseloss = AverageMeter()
                val_l1loss = AverageMeter()

                for inputs, labels, info in val_loader:
                    for key in inputs:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                    labels = labels.unsqueeze(1).cuda()
                    outputs,_,_ = self.model(inputs)

                    loss_mse = MSELoss(outputs, labels)
                    loss_l1 = L1Loss(outputs, labels)

                    val_mseloss.update(loss_mse.item())
                    val_l1loss.update(loss_l1.item())

                    bar.set_postfix(**{'mse':'{:.3f}'.format(val_mseloss.avg),'l1':'{:.3f}'.format(val_l1loss.avg)})
                    bar.update(1)
                bar.close()
            
            is_best = False
            if val_l1loss.avg < best_loss:
                best_loss = val_l1loss.avg
                is_best = True
                state_dict = {
                    'state_dict': self.model.state_dict(),
                    'epoch': epoch,
                    'best_loss': best_loss
                }
                torch.save(state_dict, os.path.join(self.save_path, "checkpoint.pth.tar"))
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                    format(epoch, val_l1loss.avg, best_loss, ' *' if is_best else ''))
            
class Fusion_Moe_Top1_Trainer2(object):
    def __init__(self, model, save_path):
        super().__init__()
        self.model = model
        self.face_moe = model.face_moe
        self.vocal_moe = model.vocal_moe
        self.save_path = save_path

        # 训练多专家
    def train_experts(self, epoch_size, train_loader, val_loader, optimizers):
        MSELoss = nn.MSELoss()
        L1Loss = nn.L1Loss()
        best_loss = 1e5
        best_experts_loss = [[1e5 for j in range(self.vocal_moe)] for i in range(self.face_moe)]

        for epoch in range(epoch_size):
            self.model.train()
            
            torch.cuda.empty_cache()
            bar = tqdm(total=len(train_loader), desc=f"Training epoch: {epoch}")
            experts_mseloss = [[AverageMeter() for j in range(self.vocal_moe)] for i in range(self.face_moe)]
            experts_l1loss = [[AverageMeter() for j in range(self.vocal_moe)] for i in range(self.face_moe)]

            # 分配不同样本到不同专家进行优化
            for inputs, labels, info in train_loader:
                for key in inputs:
                    inputs[key] = [i.cuda() for i in inputs[key]]
                outputs, face_id, vocal_id = self.model(inputs)

                labels = labels.unsqueeze(1).cuda()

                optimizers[face_id][vocal_id].zero_grad()
                loss_mse = MSELoss(outputs, labels)
                loss_l1 = L1Loss(outputs, labels)
                experts_mseloss[face_id][vocal_id].update(loss_mse.item())
                experts_l1loss[face_id][vocal_id].update(loss_l1.item())

                loss = loss_mse + loss_l1

                loss.backward()
                optimizers[face_id][vocal_id].step()
                showdic={}
                for i in range(self.face_moe):
                    for j in range(self.vocal_moe):
                        showdic[f"e{i}{j}"]='mse:{:.3f},l1:{:.3f}'.format(experts_mseloss[i][j].avg, experts_l1loss[i][j].avg)
                
                bar.set_postfix(**showdic)
                bar.update(1)
            bar.close()
            print(showdic)

            self.model.eval()

            with torch.no_grad():
                bar = tqdm(total=len(val_loader), desc=f"Valing epoch: {epoch}")
                val_mseloss = AverageMeter()
                val_l1loss = AverageMeter()
                val_experts_l1loss = [[AverageMeter() for j in range(self.vocal_moe)] for i in range(self.face_moe)]

                for inputs, labels, info in val_loader:
                    for key in inputs:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                    labels = labels.unsqueeze(1).cuda()
                    outputs,face_id,vocal_id = self.model(inputs)

                    loss_mse = MSELoss(outputs, labels)
                    loss_l1 = L1Loss(outputs, labels)

                    val_mseloss.update(loss_mse.item())
                    val_l1loss.update(loss_l1.item())
                    val_experts_l1loss[face_id][vocal_id].update(loss_l1.item())

                    bar.set_postfix(**{'mse':'{:.3f}'.format(val_mseloss.avg),'l1':'{:.3f}'.format(val_l1loss.avg)})
                    bar.update(1)
                bar.close()
            
            is_best = False
            if val_l1loss.avg < best_loss:
                best_loss = val_l1loss.avg
                is_best = True
                state_dict = {
                    'state_dict': self.model.state_dict(),
                    'epoch': epoch,
                    'best_loss': best_loss
                }
                torch.save(state_dict, os.path.join(self.save_path, "checkpoint.pth.tar"))
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                    format(epoch, val_l1loss.avg, best_loss, ' *' if is_best else ''))
            
            for i in range(self.face_moe):
                for j in range(self.vocal_moe):
                    is_best = False
                    if val_experts_l1loss[i][j].avg < best_experts_loss[i][j]:
                        best_experts_loss[i][j] = val_experts_l1loss[i][j].avg
                        is_best = True
                        state_dict = {
                            'state_dict': self.model.fusion_experts[i][j].state_dict(),
                            'epoch': epoch,
                            'best_loss': best_experts_loss[i][j]
                        }
                        torch.save(state_dict, os.path.join(self.save_path, f"e{i}{j}_checkpoint.pth.tar"))
                    print('e{}{} model ACC: {:3f}  best: {:3f}{}\n'.
                            format(i, j, val_experts_l1loss[i][j].avg, best_experts_loss[i][j], ' *' if is_best else ''))

class RE_Trainer(object):
    def __init__(self, model, tb_path, aux_weight=0.01):
        super().__init__()
        self.model = model
        self.moe_num = model.moe_num
        self.MSELoss = weighted_mse_loss
        self.L1Loss = weighted_l1_loss
        self.ex_MSELoss = nn.MSELoss()
        self.ex_L1Loss = nn.L1Loss()
        self.aux_loss = moe_aux_loss
        self.aux_weight = aux_weight
        self.writer = SummaryWriter(tb_path)
        self.save_path = tb_path

    def train_one_epoch(self, epoch, data_loader, optimizer):
        self.model.train()
        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        train_iters = len(data_loader)
        experts_dist = [[0 for i in range(10)] for k in range(self.moe_num)]
        feat_list = []
        cluster_list = []
        bar = tqdm(total=train_iters, desc=f"Training epoch: {epoch}")
        # for inputs in data_loader:
        for inputs, labels, weights, info in data_loader:
            for key in inputs:
                if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                    inputs[key] = inputs[key].cuda()
                else:
                    inputs[key] = [i.cuda() for i in inputs[key]]
                    
            label_level = [int(label.item()*10) for label in labels]
            labels = labels.unsqueeze(1).cuda()
            weights = weights.unsqueeze(1).cuda()
            bs = labels.shape[0]
            
            # forward
            outputs, expert_outputs, expert_weights ,expert_id, feat = self.model(inputs)
            
            # 记录专家训练的数据分布
            for id, level in zip(expert_id, label_level):
                experts_dist[id][level] += 1
            feat_list.append(feat)
            cluster_list.append(expert_id)

            loss_mse = self.MSELoss(outputs, labels, weights)
            loss_l1 = self.L1Loss(outputs, labels, weights)
            expert_loss = 0.0
            for i in range(self.moe_num):
                expert_loss += self.ex_MSELoss(expert_outputs[i], labels) + self.ex_L1Loss(expert_outputs[i], labels)

            aux_loss = self.aux_loss(expert_weights, expert_id, self.moe_num, self.aux_weight)

            optimizer.zero_grad()
            loss = loss_mse + loss_l1 + expert_loss + aux_loss
            loss.backward()
            optimizer.step()

            losses_mse.update(loss_mse.item(), bs)
            losses_l1.update(loss_l1.item(), bs)

            bar.set_postfix({'MSE ': losses_mse.avg, 'L1 ' : losses_l1.avg})

            bar.update(1)

        bar.close()
        print('Epoch: [{}] : Loss_MSE {:.3f} Loss_L1 {:.3f}'.format(epoch, losses_mse.avg, losses_l1.avg))

        for i in range(self.moe_num):
            print(f"expert{i}:{experts_dist[i]}")
        feat_list = torch.cat(feat_list).cpu().detach().numpy()
        cluster_list = torch.cat(cluster_list).cpu().detach().numpy()

        self.writer.add_scalars('Loss_MSE', {"train": losses_mse.avg}, epoch)
        self.writer.add_scalars('Loss_L1', {"train": losses_l1.avg}, epoch)

        return feat_list, cluster_list

class ARE_Trainer(object):
    def __init__(self, model, clip_model, attr_text, tb_path, aux_weight=0.01, age_split=False):
        super().__init__()

        self.model = model
        self.clip_model = clip_model
        self.attr_text = attr_text
        self.moe_num = model.moe_num
        self.MSELoss = weighted_mse_loss
        self.L1Loss = weighted_l1_loss
        self.ex_MSELoss = nn.MSELoss()
        self.ex_L1Loss = nn.L1Loss()
        self.aux_loss = moe_aux_loss
        self.aux_weight = aux_weight
        self.writer = SummaryWriter(tb_path)
        self.save_path = tb_path
        self.age_split = age_split

    def train_one_epoch(self, epoch, data_loader, optimizer):
        self.model.train()
        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        train_iters = len(data_loader)
        experts_dist = [[0 for i in range(10)] for k in range(self.moe_num)]
        feat_list = []
        cluster_list = []
        bar = tqdm(total=train_iters, desc=f"Training epoch: {epoch}")
        # for inputs in data_loader:
        for inputs, labels, weights, info in data_loader:
            for key in inputs:
                if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                    inputs[key] = inputs[key].cuda()
                else:
                    inputs[key] = [i.cuda() for i in inputs[key]]

            label_level = [int(label.item()*10) for label in labels]
            labels = labels.unsqueeze(1).cuda()
            weights = weights.unsqueeze(1).cuda()
            bs = labels.shape[0]
            
            with torch.no_grad():
                if "face_vector" in inputs:
                    if self.age_split:
                        attr_sim = {}
                        for key in self.attr_text["face"]:
                            attr_sim[key] = self.clip_model["face"].cos_sim(self.attr_text["face"][key], inputs["face_vector"])
                        attr_sim["age"] = [item["age"] for item in info]
                    else:
                        attr_sim = self.clip_model["face"].cos_sim(self.attr_text["face"], inputs["face_vector"])
                elif "vocal_vector" in inputs:
                    if self.age_split:
                        attr_sim = {}
                        for key in self.attr_text["vocal"]:
                            attr_sim[key] = self.clip_model["vocal"].cos_sim(self.attr_text["vocal"][key], inputs["vocal_vector"])
                        attr_sim["age"] = [item["age"] for item in info]
                    else:
                        attr_sim = self.clip_model["vocal"].cos_sim(self.attr_text["vocal"], inputs["vocal_vector"])

            # forward
            outputs, expert_outputs, expert_weights, expert_id, feat = self.model(inputs, attr_sim)
            
            # 记录专家训练的数据分布
            for id, level in zip(expert_id, label_level):
                experts_dist[id][level] += 1
            feat_list.append(feat)
            cluster_list.append(expert_id)

            loss_mse = self.MSELoss(outputs, labels, weights)
            loss_l1 = self.L1Loss(outputs, labels, weights)
            expert_loss = 0.0
            for i in range(self.moe_num):
                expert_loss += self.ex_MSELoss(expert_outputs[i], labels) + self.ex_L1Loss(expert_outputs[i], labels)
            
            if self.moe_num > 1:
                aux_loss = self.aux_loss(expert_weights, expert_id, self.moe_num, self.aux_weight)
            else:
                aux_loss = 0

            optimizer.zero_grad()
            loss = loss_mse + loss_l1 + expert_loss + aux_loss
            loss.backward()
            optimizer.step()

            losses_mse.update(loss_mse.item(), bs)
            losses_l1.update(loss_l1.item(), bs)

            bar.set_postfix({'MSE ': losses_mse.avg, 'L1 ' : losses_l1.avg})

            bar.update(1)

        bar.close()
        print('Epoch: [{}] : Loss_MSE {:.3f} Loss_L1 {:.3f}'.format(epoch, losses_mse.avg, losses_l1.avg))

        for i in range(self.moe_num):
            print(f"expert{i}:{experts_dist[i]}")
        feat_list = torch.cat(feat_list).cpu().detach().numpy()
        cluster_list = torch.cat(cluster_list).cpu().detach().numpy()

        self.writer.add_scalars('Loss_MSE', {"train": losses_mse.avg}, epoch)
        self.writer.add_scalars('Loss_L1', {"train": losses_l1.avg}, epoch)

        return feat_list, cluster_list


class MRE_Trainer(object):
    def __init__(self, model, tb_path):
        super().__init__()

        self.model = model
        self.face_moe = model.face_moe
        self.vocal_moe = model.vocal_moe
        self.ex_MSELoss = nn.MSELoss()
        self.ex_L1Loss = nn.L1Loss()
        self.MSELoss = weighted_mse_loss
        self.L1Loss = weighted_l1_loss
        self.writer = SummaryWriter(tb_path)
        self.save_path = tb_path

    def train_one_epoch(self, epoch, data_loader, optimizer):
        self.model.train()
        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        train_iters = len(data_loader)
        bar = tqdm(total=train_iters, desc=f"Training epoch: {epoch}")
        # for inputs in data_loader:
        for inputs, labels, weights, info in data_loader:
            for key in inputs:
                if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                    inputs[key] = inputs[key].cuda()
                else:
                    inputs[key] = [i.cuda() for i in inputs[key]]

            labels = labels.unsqueeze(1).cuda()
            weights = weights.unsqueeze(1).cuda()
            bs = labels.shape[0]
            
            # forward
            outputs, expert_outputs = self.model(inputs)

            
            loss_mse = self.MSELoss(outputs, labels, weights)
            loss_l1 = self.L1Loss(outputs, labels, weights)
            expert_loss = 0.0
            for i in range(self.face_moe):
                for j in range(self.vocal_moe):
                    expert_loss += self.ex_MSELoss(expert_outputs[i][j], labels) + self.ex_L1Loss(expert_outputs[i][j], labels)

            optimizer.zero_grad()
            loss = loss_mse + loss_l1 + expert_loss
            loss.backward()
            optimizer.step()

            losses_mse.update(loss_mse.item(), bs)
            losses_l1.update(loss_l1.item(), bs)

            bar.set_postfix({'MSE ': losses_mse.avg, 'L1 ' : losses_l1.avg})

            bar.update(1)

        bar.close()
        print('Epoch: [{}] : Loss_MSE {:.3f} Loss_L1 {:.3f}'.format(epoch, losses_mse.avg, losses_l1.avg))

        self.writer.add_scalars('Loss_MSE', {"train": losses_mse.avg}, epoch)
        self.writer.add_scalars('Loss_L1', {"train": losses_l1.avg}, epoch)
        
class MARE_Trainer(object):
    def __init__(self, model, clip_model, attr_text, tb_path, age_split=False):
        super().__init__()

        self.model = model
        self.face_moe = model.face_moe
        self.vocal_moe = model.vocal_moe
        self.clip_model = clip_model
        self.attr_text = attr_text
        self.MSELoss = weighted_mse_loss
        self.L1Loss = weighted_l1_loss
        self.ex_MSELoss = nn.MSELoss()
        self.ex_L1Loss = nn.L1Loss()
        self.writer = SummaryWriter(tb_path)
        self.save_path = tb_path
        self.age_split = age_split

    def train_one_epoch(self, epoch, data_loader, optimizer):
        self.model.train()
        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        train_iters = len(data_loader)
        bar = tqdm(total=train_iters, desc=f"Training epoch: {epoch}")
        # for inputs in data_loader:
        for inputs, labels, weights, info in data_loader:
            for key in inputs:
                if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                    inputs[key] = inputs[key].cuda()
                else:
                    inputs[key] = [i.cuda() for i in inputs[key]]

            labels = labels.unsqueeze(1).cuda()
            weights = weights.unsqueeze(1).cuda()
            bs = labels.shape[0]
            
            with torch.no_grad():
                if self.age_split:
                    face_attr_sim = {}
                    for key in self.attr_text["face"]:
                        face_attr_sim[key] = self.clip_model["face"].cos_sim(self.attr_text["face"][key], inputs["face_vector"])
                    face_attr_sim["age"] = [item["age"] for item in info]

                    vocal_attr_sim = {}
                    for key in self.attr_text["vocal"]:
                        vocal_attr_sim[key] = self.clip_model["vocal"].cos_sim(self.attr_text["vocal"][key], inputs["vocal_vector"])
                    vocal_attr_sim["age"] = [item["age"] for item in info]
                else:
                    face_attr_sim = self.clip_model["face"].cos_sim(self.attr_text["face"], inputs["face_vector"])
                    vocal_attr_sim = self.clip_model["vocal"].cos_sim(self.attr_text["vocal"], inputs["vocal_vector"])

            # forward
            outputs, expert_outputs = self.model(inputs, face_attr_sim, vocal_attr_sim)

            loss_mse = self.MSELoss(outputs, labels, weights)
            loss_l1 = self.L1Loss(outputs, labels, weights)
            expert_loss = 0.0
            for i in range(self.face_moe):
                for j in range(self.vocal_moe):
                    expert_loss += self.ex_MSELoss(expert_outputs[i][j], labels) + self.ex_L1Loss(expert_outputs[i][j], labels)

            optimizer.zero_grad()
            loss = loss_mse + loss_l1 + expert_loss
            loss.backward()
            optimizer.step()

            losses_mse.update(loss_mse.item(), bs)
            losses_l1.update(loss_l1.item(), bs)

            bar.set_postfix({'MSE ': losses_mse.avg, 'L1 ' : losses_l1.avg})

            bar.update(1)

        bar.close()
        print('Epoch: [{}] : Loss_MSE {:.3f} Loss_L1 {:.3f}'.format(epoch, losses_mse.avg, losses_l1.avg))

        self.writer.add_scalars('Loss_MSE', {"train": losses_mse.avg}, epoch)
        self.writer.add_scalars('Loss_L1', {"train": losses_l1.avg}, epoch)


class Clip_ds_Trainer(object):
    def __init__(self, model, tb_path):
        super().__init__()
        self.model = model
        self.MSELoss = weighted_mse_loss
        self.L1Loss = weighted_l1_loss
        self.writer = SummaryWriter(tb_path)
        self.save_path = tb_path

    def train_one_epoch(self, epoch, data_loader, optimizer):
        self.model.train()
        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        train_iters = len(data_loader)
        bar = tqdm(total=train_iters, desc=f"Training epoch: {epoch}")
        # for inputs in data_loader:
        for inputs, labels, weights, info in data_loader:
            for key in inputs:
                if key == "face_vector" or key == "vocal_vector":
                    inputs[key] = inputs[key].cuda()
                else:
                    inputs[key] = [i.cuda() for i in inputs[key]]

            labels = labels.unsqueeze(1).cuda()
            weights = weights.unsqueeze(1).cuda()
            bs = labels.shape[0]

            # forward
            outputs = self.model(inputs)

            loss_mse = self.MSELoss(outputs, labels, weights)
            loss_l1 = self.L1Loss(outputs, labels, weights)

            optimizer.zero_grad()
            loss = loss_mse + loss_l1
            loss.backward()
            optimizer.step()

            losses_mse.update(loss_mse.item(), bs)
            losses_l1.update(loss_l1.item(), bs)

            bar.set_postfix({'MSE ': losses_mse.avg, 'L1 ' : losses_l1.avg})

            bar.update(1)

        bar.close()
        print('Epoch: [{}] : Loss_MSE {:.3f} Loss_L1 {:.3f}'.format(epoch, losses_mse.avg, losses_l1.avg))

        self.writer.add_scalars('Loss_MSE', {"train": losses_mse.avg}, epoch)
        self.writer.add_scalars('Loss_L1', {"train": losses_l1.avg}, epoch)


def set_module_mode(model):
    # 遍历所有直接子模块
    for name, module in model.named_children():
        # 检查模块是否有可训练参数
        has_trainable_params = any(p.requires_grad for p in module.parameters())
        
        if has_trainable_params:
            # 有可训练参数 → 设置为train模式
            module.train()
        else:
            # 无任何可训练参数 → 设置为eval模式
            module.eval()



