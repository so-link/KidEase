from __future__ import print_function, absolute_import
from utils.meters import AverageMeter
import torch
import torch.nn as nn
from tqdm import tqdm
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from .loss import weighted_mse_loss, weighted_l1_loss

class Evaluator(object):
    def __init__(self, model, gpu_id, tb_path, is_mp):
        super(Evaluator, self).__init__()
        self.model = model
        self.MSELoss = nn.MSELoss()
        self.L1Loss = nn.L1Loss()
        self.gpu_id = gpu_id
        self.is_mp = is_mp
        # self.segments = [0, 0.05, 0.35, 0.65]
        # self.segments_gap = [0.05, 0.3, 0.3, 0.35]
        if self.gpu_id == 0:
            self.writer = SummaryWriter(tb_path)

    def evaluate(self, epoch, data_loader):
        self.model.eval()

        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        # segment_meters = {f'segment_{i}': AverageMeter()for i in range(len(self.segments))}
        
        with torch.no_grad():
            if self.gpu_id == 0:
                bar = tqdm(total=len(data_loader), desc=f"Valing")
            for inputs, labels,_, info in data_loader:
                for key in inputs:
                    if key == "vocal_new":
                        inputs[key] = inputs[key].cuda()
                    else:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                labels = labels.unsqueeze(1).cuda()
                bs = labels.shape[0]
                
                # forward without backward
                logits = self.model(inputs)
                loss_mse = self.MSELoss(logits, labels)
                loss_l1 = self.L1Loss(logits, labels)
                # segment_losses, segment_counts = self._segmented_l1_loss(logits, labels)

                losses_mse.update(loss_mse.item(), bs)
                losses_l1.update(loss_l1.item(), bs)
                # for i, (name, meter) in enumerate(segment_meters.items()):
                #     if segment_counts[i] > 0:
                #         meter.update(segment_losses[i], segment_counts[i])

                # aggregate metric from different process
                ag_loss_mse = self._aggregate(losses_mse)
                ag_loss_l1 = self._aggregate(losses_l1)

                if self.gpu_id == 0:
                    bar.set_postfix({'MSE ': '{:.3f}'.format(ag_loss_mse), 'L1 ' : '{:.3f}'.format(ag_loss_l1)})
                    bar.update(1)
            if self.gpu_id == 0:
                bar.close()
                print('Val_Loss_MSE {:.3f} Val_Loss_L1 {:.3f}'.format(ag_loss_mse, ag_loss_l1))
                # print([f"{meter.avg:.3f}" for (name, meter) in segment_meters.items()])
                self.writer.add_scalars('Loss_MSE', {"val": ag_loss_mse}, epoch)
                self.writer.add_scalars('Loss_L1', {"val": ag_loss_l1}, epoch)
        # ag_loss_segmented_l1 = sum([meter.avg / self.segments_gap[i] for i, (name, meter) in enumerate(segment_meters.items())]) / len(segment_meters)
        # return ag_loss_segmented_l1
        return ag_loss_l1
    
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
    
    def _segmented_l1_loss(self, pred, target):
        """计算分段L1损失，返回各分段损失和数量"""
        segment_losses = []
        segment_counts = []
        
        # 计算绝对误差
        abs_error = torch.abs(pred - target)
        
        # 处理中间区间 [segments[i], segments[i+1])
        for i in range(0, len(self.segments) - 1):
            mask = (target >= self.segments[i]) & (target < self.segments[i+1])
            loss = torch.mean(abs_error[mask]) if mask.any() else 0.0
            segment_losses.append(loss.item() if isinstance(loss, torch.Tensor) else loss)
            count = mask.sum().item()
            segment_counts.append(count)
        
        # 处理最后一个区间 [segments[-1], ∞)
        mask = target >= self.segments[-1]
        loss = torch.mean(abs_error[mask]) if mask.any() else 0.0
        segment_losses.append(loss.item() if isinstance(loss, torch.Tensor) else loss)
        count = mask.sum().item()
        segment_counts.append(count)
        
        return segment_losses, segment_counts
    
class RE_Evaluator(object):
    def __init__(self, model, tb_path):
        super().__init__()
        self.model = model
        self.MSELoss = nn.MSELoss()
        self.L1Loss = nn.L1Loss()
        self.writer = SummaryWriter(tb_path)

    def evaluate(self, epoch, data_loader):
        self.model.eval()

        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        
        with torch.no_grad():
            bar = tqdm(total=len(data_loader), desc=f"Valing")

            for inputs, labels, _, info in data_loader:
                for key in inputs:
                    if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                        inputs[key] = inputs[key].cuda()
                    else:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                        
                labels = labels.unsqueeze(1).cuda()
                bs = labels.shape[0]
                
                # forward without backward
                logits,_ = self.model(inputs)
                loss_mse = self.MSELoss(logits, labels)
                loss_l1 = self.L1Loss(logits, labels)

                losses_mse.update(loss_mse.item(), bs)
                losses_l1.update(loss_l1.item(), bs)

                bar.set_postfix({'MSE ': '{:.3f}'.format(losses_mse.avg), 'L1 ' : '{:.3f}'.format(losses_l1.avg)})
                bar.update(1)

            bar.close()
            print('Val_Loss_MSE {:.3f} Val_Loss_L1 {:.3f}'.format(losses_mse.avg, losses_l1.avg))
            self.writer.add_scalars('Loss_MSE', {"val": losses_mse.avg}, epoch)
            self.writer.add_scalars('Loss_L1', {"val": losses_l1.avg}, epoch)

        return losses_l1.avg
    
class ARE_Evaluator(object):
    def __init__(self, model, clip_model, attr_text, tb_path, age_split=False):
        super().__init__()
        self.model = model
        self.clip_model = clip_model
        self.attr_text = attr_text
        self.MSELoss = nn.MSELoss()
        self.L1Loss = nn.L1Loss()
        self.writer = SummaryWriter(tb_path)
        self.age_split = age_split

    def evaluate(self, epoch, data_loader):
        self.model.eval()

        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        
        with torch.no_grad():
            bar = tqdm(total=len(data_loader), desc=f"Valing")

            for inputs, labels, _, info in data_loader:
                for key in inputs:
                    if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                        inputs[key] = inputs[key].cuda()
                    else:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                labels = labels.unsqueeze(1).cuda()
                bs = labels.shape[0]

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
                
                # forward without backward
                logits,_ = self.model(inputs, attr_sim)
                loss_mse = self.MSELoss(logits, labels)
                loss_l1 = self.L1Loss(logits, labels)

                losses_mse.update(loss_mse.item(), bs)
                losses_l1.update(loss_l1.item(), bs)

                bar.set_postfix({'MSE ': '{:.3f}'.format(losses_mse.avg), 'L1 ' : '{:.3f}'.format(losses_l1.avg)})
                bar.update(1)

            bar.close()
            print('Val_Loss_MSE {:.3f} Val_Loss_L1 {:.3f}'.format(losses_mse.avg, losses_l1.avg))
            self.writer.add_scalars('Loss_MSE', {"val": losses_mse.avg}, epoch)
            self.writer.add_scalars('Loss_L1', {"val": losses_l1.avg}, epoch)

        return losses_l1.avg
    
    
class MRE_Evaluator(object):
    def __init__(self, model, tb_path):
        super(MRE_Evaluator, self).__init__()
        self.model = model
        self.MSELoss = nn.MSELoss()
        self.L1Loss = nn.L1Loss()
        self.writer = SummaryWriter(tb_path)

    def evaluate(self, epoch, data_loader):
        self.model.eval()

        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        
        with torch.no_grad():
            bar = tqdm(total=len(data_loader), desc=f"Valing")
            for inputs, labels,_, info in data_loader:
                for key in inputs:
                    if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                        inputs[key] = inputs[key].cuda()
                    else:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                        
                labels = labels.unsqueeze(1).cuda()
                bs = labels.shape[0]
                
                # forward without backward
                logits = self.model(inputs)
                loss_mse = self.MSELoss(logits, labels)
                loss_l1 = self.L1Loss(logits, labels)

                losses_mse.update(loss_mse.item(), bs)
                losses_l1.update(loss_l1.item(), bs)

                bar.set_postfix({'MSE ': '{:.3f}'.format(losses_mse.avg), 'L1 ' : '{:.3f}'.format(losses_l1.avg)})
                bar.update(1)
            bar.close()
            print('Val_Loss_MSE {:.3f} Val_Loss_L1 {:.3f}'.format(losses_mse.avg, losses_l1.avg))
            self.writer.add_scalars('Loss_MSE', {"val": losses_mse.avg}, epoch)
            self.writer.add_scalars('Loss_L1', {"val": losses_l1.avg}, epoch)
        return losses_l1.avg
    
class MARE_Evaluator(object):
    def __init__(self, model, clip_model, attr_text, tb_path, age_split=False):
        super().__init__()
        self.model = model
        self.clip_model = clip_model
        self.attr_text = attr_text
        self.MSELoss = nn.MSELoss()
        self.L1Loss = nn.L1Loss()
        self.writer = SummaryWriter(tb_path)
        self.age_split = age_split

    def evaluate(self, epoch, data_loader):
        self.model.eval()

        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        
        with torch.no_grad():
            bar = tqdm(total=len(data_loader), desc=f"Valing")

            for inputs, labels, _, info in data_loader:
                for key in inputs:
                    if key == "face_vector" or key == "vocal_vector" or key == "vocal_new":
                        inputs[key] = inputs[key].cuda()
                    else:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                labels = labels.unsqueeze(1).cuda()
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
                outputs = self.model(inputs, face_attr_sim, vocal_attr_sim)
                loss_mse = self.MSELoss(outputs, labels)
                loss_l1 = self.L1Loss(outputs, labels)

                losses_mse.update(loss_mse.item(), bs)
                losses_l1.update(loss_l1.item(), bs)

                bar.set_postfix({'MSE ': '{:.3f}'.format(losses_mse.avg), 'L1 ' : '{:.3f}'.format(losses_l1.avg)})
                bar.update(1)

            bar.close()
            print('Val_Loss_MSE {:.3f} Val_Loss_L1 {:.3f}'.format(losses_mse.avg, losses_l1.avg))
            self.writer.add_scalars('Loss_MSE', {"val": losses_mse.avg}, epoch)
            self.writer.add_scalars('Loss_L1', {"val": losses_l1.avg}, epoch)

        return losses_l1.avg
    
class Clip_ds_Evaluator(object):
    def __init__(self, model, tb_path):
        super().__init__()
        self.model = model
        self.MSELoss = nn.MSELoss()
        self.L1Loss = nn.L1Loss()
        self.writer = SummaryWriter(tb_path)

    def evaluate(self, epoch, data_loader):
        self.model.eval()

        losses_mse = AverageMeter()
        losses_l1 = AverageMeter()
        
        with torch.no_grad():
            bar = tqdm(total=len(data_loader), desc=f"Valing")

            for inputs, labels, _, info in data_loader:
                for key in inputs:
                    if key == "face_vector" or key == "vocal_vector":
                        inputs[key] = inputs[key].cuda()
                    else:
                        inputs[key] = [i.cuda() for i in inputs[key]]
                labels = labels.unsqueeze(1).cuda()
                bs = labels.shape[0]

                # forward
                outputs = self.model(inputs)
                loss_mse = self.MSELoss(outputs, labels)
                loss_l1 = self.L1Loss(outputs, labels)

                losses_mse.update(loss_mse.item(), bs)
                losses_l1.update(loss_l1.item(), bs)

                bar.set_postfix({'MSE ': '{:.3f}'.format(losses_mse.avg), 'L1 ' : '{:.3f}'.format(losses_l1.avg)})
                bar.update(1)

            bar.close()
            print('Val_Loss_MSE {:.3f} Val_Loss_L1 {:.3f}'.format(losses_mse.avg, losses_l1.avg))
            self.writer.add_scalars('Loss_MSE', {"val": losses_mse.avg}, epoch)
            self.writer.add_scalars('Loss_L1', {"val": losses_l1.avg}, epoch)

        return losses_l1.avg

