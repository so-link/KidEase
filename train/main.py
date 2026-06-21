from __future__ import print_function, absolute_import
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from model import get_model, get_backbone, get_cluster, get_protype, get_experts, get_multi_experts, get_fusion_experts, get_fusion_cluster, get_fusion_moe_age_model, get_fusion_moe_top1_model, get_re_model, get_reweight_model, get_mre_model, get_are_model, get_clip_model, get_mare_model, get_clip_ds_model
from dataset import get_data, get_data_moe, get_data_weighted
from proceed import get_proceed, get_proceed_moe, get_proceed_fusion_moe, get_proceed_fusion, get_proceed_fusion_moe_top1, get_re_proceed, get_mre_proceed, get_are_proceed, get_mare_proceed, get_clip_ds_proceed
from proceed.feature_visual import tsne_feat_cluster
from utils.logger import Logger
from utils.serialization import load_checkpoint, save_checkpoint
import os
import sys
from torch.distributed import init_process_group, destroy_process_group, barrier
import torch.multiprocessing as mp
import torch.distributed as dist
import random
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 设置随机种子，确保可复现性
def set_seed(seed):
    # seed init.
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
 
    # torch seed init.
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.enabled = False # train speed is slower after enabling this opts.

def ddp_setup(rank, world_size, args):
   """
   Args:
       rank: Unique identifier of each process
       world_size: Total number of processes
   """
   os.environ["MASTER_ADDR"] = args.master_address
   os.environ["MASTER_PORT"] = args.master_port
   init_process_group(backend="nccl", rank=rank, world_size=world_size)
   torch.cuda.set_device(rank)

def get_optimizer(model, cfg, is_schedule=True):
    params = [{"params": [value]} for _, value in model.named_parameters() if value.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg['LR'], weight_decay=cfg['WEIGHT_DECAY'])
    if is_schedule:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg['STEP_SIZE'], gamma=cfg['GAMMA'])
    return optimizer

def get_mmoe_optimizer(model, cfg, is_schedule=True):
    params = [{"params": [value]} for _, value in model.fusion_regressor.named_parameters() if value.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg['LR'], weight_decay=cfg['WEIGHT_DECAY'])
    if is_schedule:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg['STEP_SIZE'], gamma=cfg['GAMMA'])
    return optimizer

# 多卡训练函数
def mp_main(rank, world_size, args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    ddp_setup(rank, world_size, args)
    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if rank == 0:
        if not os.path.exists(log_save_path):
            os.mkdir(log_save_path)
        sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
        print("==========\nArgs:{}\n==========".format(args))
        print(cfg)

    # Preparation
    train_loader, val_loader = get_data_weighted(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS']//world_size,centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=True)

    model = get_model(cfg['MODAL_SET'], cfg['CHECK_POINTS'], cfg['EXTRACT_NUM'], cfg['HIDDEN_NUM'], gpu_id=rank, is_mp=True)
    optimizer = get_optimizer(model, cfg)
    trainer, evaluator = get_proceed(model, gpu_id=rank, tb_path=log_save_path, is_mp=True)

    # Begin
    best_result = 1e5
    for epoch in range(cfg['EPOCH']):
        trainer.train_one_epoch(epoch, train_loader, optimizer)
        torch.cuda.empty_cache()
        if (epoch + 1) % cfg['EVAL_STEP'] == 0 or (epoch + 1) == cfg['EPOCH'] :
            result = evaluator.evaluate(epoch, val_loader)
            if rank == 0:
                if result < best_result:
                    is_best = True
                    best_result = result
                    save_checkpoint({
                        'state_dict': model.module.state_dict(),
                        'epoch': epoch,
                        'acc': best_result,
                        }, fpath=os.path.join(log_save_path, 'checkpoint.pth.tar'))
                    
                else:
                    is_best = False
                print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                    format(epoch, result, best_result, ' *' if is_best else ''))
    barrier()
    dist.destroy_process_group()

# 单卡训练函数
def sp_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_weighted(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)

    model = get_model(cfg['MODAL_SET'], cfg['CHECK_POINTS'], cfg['EXTRACT_NUM'], cfg['HIDDEN_NUM'], gpu_id=0, is_mp=False)
    optimizer = get_optimizer(model, cfg)
    trainer, evaluator = get_proceed(model, gpu_id=0, tb_path=log_save_path, is_mp=False)

    # Begin
    best_result = 1e5
    for epoch in range(cfg['EPOCH']):
        trainer.train_one_epoch(epoch, train_loader, optimizer)
        torch.cuda.empty_cache()
        if (epoch + 1) % cfg['EVAL_STEP'] == 0 or (epoch + 1) == cfg['EPOCH'] :
            result = evaluator.evaluate(epoch, val_loader)
            if result < best_result:
                is_best = True
                best_result = result
                save_checkpoint({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'acc': best_result,
                    }, fpath=os.path.join(log_save_path, 'checkpoint.pth.tar'))
                
            else:
                is_best = False
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                format(epoch, result, best_result, ' *' if is_best else ''))

# 单模态多专家训练
def moe_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_moe(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)

    # 获取预训练的模型
    backbone = get_backbone(cfg['MODAL_SET'][0], cfg['CHECK_POINTS'])

    # 加载moe训练器
    moe_trainer = get_proceed_moe(cfg['MOE_NUM'], log_save_path)

    # 提取特征并保存
    feature_dic = moe_trainer.get_feature(backbone, train_loader)

    # 对特征进行聚类
    cluster = get_cluster(cfg['MODAL_SET'][0], cfg['HIDDEN_NUM'], cfg['MOE_NUM'])
    optimizer = get_optimizer(cluster, cfg, is_schedule=False)
    cluster_result = moe_trainer.train_cluster(cfg['CLUSTER_EPOCH'], feature_dic, cluster, optimizer, cfg['CLUSTER_TYPE'])

    # 训练原型层，将特征映射为高斯分布的聚簇
    protype = get_protype(cfg['MODAL_SET'][0], cfg['HIDDEN_NUM'], cfg['MOE_NUM'])
    optimizer = get_optimizer(protype, cfg)
    protype_dic = moe_trainer.train_protype(cfg['PROTYPE_EPOCH'], train_loader, feature_dic, cluster_result, protype, optimizer)

    # 进行多专家训练
    # train_loader, val_loader = get_data(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)
    modules_to_train = ["time_extractor", "regressor"]
    experts = get_experts(cfg['MODAL_SET'][0], cfg['MOE_NUM'], cfg['CHECK_POINTS'], modules_to_train)
    optimizers = [get_optimizer(experts[i], cfg) for i in range(cfg['MOE_NUM'])]
    moe_trainer.train_experts(cfg['EPOCH'], train_loader, val_loader, backbone, cluster_result, protype_dic, experts, optimizers)

# 多模态多专家训练
def mmoe_main(args):
        # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_moe(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)

    # 加载各模态的多专家模型
    model = get_multi_experts(cfg['MODAL_SET'], cfg['CHECK_POINTS'], cfg["MOE_NUM"])
    optimizer = get_mmoe_optimizer(model, cfg)
    trainer, evaluator = get_proceed(model, gpu_id=0, tb_path=log_save_path, is_mp=False)

    # Begin
    best_result = 1e5
    for epoch in range(cfg['EPOCH']):
        trainer.train_one_epoch(epoch, train_loader, optimizer)
        torch.cuda.empty_cache()
        if (epoch + 1) % cfg['EVAL_STEP'] == 0 or (epoch + 1) == cfg['EPOCH'] :
            result = evaluator.evaluate(epoch, val_loader)
            if result < best_result:
                is_best = True
                best_result = result
                save_checkpoint({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'acc': best_result,
                    }, fpath=os.path.join(log_save_path, 'checkpoint.pth.tar'))
                
            else:
                is_best = False
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                format(epoch, result, best_result, ' *' if is_best else ''))

def fusion_moe_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_moe(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)
    
    # 加载模型
    fusion_experts = get_fusion_experts(cfg['MOE_NUM'], cfg['CHECK_POINTS'])

    # 加载moe训练器
    moe_trainer = get_proceed_fusion_moe(fusion_experts, log_save_path)

    # 提取特征
    moe_trainer.get_feature(train_loader)

    # 聚类划分
    cluster = get_fusion_cluster(cfg['MOE_NUM'])
    optimizer = get_optimizer(cluster, cfg, is_schedule=False)
    moe_trainer.train_cluster(cfg['CLUSTER_EPOCH'], cluster, optimizer, cfg['CLUSTER_TYPE'])

    # 原型映射
    optimizer = get_optimizer(fusion_experts.protype, cfg)
    moe_trainer.train_protype(cfg['PROTYPE_EPOCH'], train_loader, optimizer)

    # 多专家训练
    optimizers = [get_optimizer(fusion_experts.experts_list[i], cfg) for i in range(cfg['MOE_NUM'])]
    moe_trainer.train_experts(cfg['EPOCH'], train_loader, val_loader, optimizers)

def fusion_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)
    
    # 加载模型
    model = get_fusion_moe_age_model(cfg['CHECK_POINTS'])
    optimizers = [get_optimizer(model.fusion_experts[i], cfg) for i in range(cfg['MOE_NUM'])]
    trainer = get_proceed_fusion(model, log_save_path)
    trainer.train_experts(cfg['EPOCH'], train_loader, val_loader, optimizers)

def fusion_moe_top1_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)
    
    # 加载模型
    model = get_fusion_moe_top1_model(cfg['MOE_NUM'], cfg['CHECK_POINTS'])
    optimizers = [[get_optimizer(model.fusion_experts[i][j], cfg) for j in range(model.vocal_moe)] for i in range(model.face_moe)]
    trainer = get_proceed_fusion_moe_top1(model, log_save_path)
    trainer.train_experts(cfg['EPOCH'], train_loader, val_loader, optimizers)

def re_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_weighted(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)

    model = get_re_model(cfg['MODAL_SET'][0], cfg['MOE_NUM'], cfg['CHECK_POINTS'])
    optimizer = get_optimizer(model, cfg)
    trainer, evaluator = get_re_proceed(model, tb_path=log_save_path, aux_weight=cfg['AUX_WEIGHT'])

    # Begin
    best_result = 1e5
    for epoch in range(cfg['EPOCH']):
        feat_list, cluster_list = trainer.train_one_epoch(epoch, train_loader, optimizer)
        torch.cuda.empty_cache()
        if (epoch + 1) % cfg['EVAL_STEP'] == 0 or (epoch + 1) == cfg['EPOCH'] :
            result = evaluator.evaluate(epoch, val_loader)
            if result < best_result:
                is_best = True
                best_result = result
                save_checkpoint({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'acc': best_result,
                    }, fpath=os.path.join(log_save_path, 'checkpoint.pth.tar'))
                tsne_feat_cluster(feat_list, cluster_list, log_save_path)
                
            else:
                is_best = False
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                format(epoch, result, best_result, ' *' if is_best else ''))
    
            
def mre_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_weighted(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)

    model = get_mre_model(cfg['MOE_NUM'], cfg['CHECK_POINTS'])
    optimizer = get_optimizer(model, cfg)
    trainer, evaluator = get_mre_proceed(model, tb_path=log_save_path)

    # Begin
    best_result = 1e5
    for epoch in range(cfg['EPOCH']):
        trainer.train_one_epoch(epoch, train_loader, optimizer)
        torch.cuda.empty_cache()
        if (epoch + 1) % cfg['EVAL_STEP'] == 0 or (epoch + 1) == cfg['EPOCH'] :
            result = evaluator.evaluate(epoch, val_loader)
            if result < best_result:
                is_best = True
                best_result = result
                save_checkpoint({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'acc': best_result,
                    }, fpath=os.path.join(log_save_path, 'checkpoint.pth.tar'))
                
            else:
                is_best = False
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                format(epoch, result, best_result, ' *' if is_best else ''))
            
def are_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_weighted(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)

    model = get_are_model(cfg['MODAL_SET'][0], cfg['MOE_NUM'], cfg['CHECK_POINTS'], cfg['AGE_SPLIT'])
    optimizer = get_optimizer(model, cfg)
    clip_model, attr_text = get_clip_model(cfg['MODAL_SET'], cfg['CLIP_CHECK_POINTS'], cfg['ATTR_CHECK_POINTS'], cfg['AGE_SPLIT'])
    trainer, evaluator = get_are_proceed(model, clip_model, attr_text, tb_path=log_save_path, aux_weight=cfg['AUX_WEIGHT'], age_split=cfg['AGE_SPLIT'])

    # Begin
    best_result = 1e5
    for epoch in range(cfg['EPOCH']):
        feat_list, cluster_list = trainer.train_one_epoch(epoch, train_loader, optimizer)
        torch.cuda.empty_cache()
        if (epoch + 1) % cfg['EVAL_STEP'] == 0 or (epoch + 1) == cfg['EPOCH'] :
            result = evaluator.evaluate(epoch, val_loader)
            if result < best_result:
                is_best = True
                best_result = result
                save_checkpoint({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'acc': best_result,
                    }, fpath=os.path.join(log_save_path, 'checkpoint.pth.tar'))
                tsne_feat_cluster(feat_list, cluster_list, log_save_path)
                
            else:
                is_best = False
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                format(epoch, result, best_result, ' *' if is_best else ''))

def mare_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_weighted(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)

    model = get_mare_model(cfg['MOE_NUM'], cfg['CHECK_POINTS'], cfg['AGE_SPLIT'])
    optimizer = get_optimizer(model, cfg)
    clip_model, attr_text = get_clip_model(cfg['MODAL_SET'], cfg['CLIP_CHECK_POINTS'], cfg['ATTR_CHECK_POINTS'], cfg['AGE_SPLIT'])
    trainer, evaluator = get_mare_proceed(model, clip_model, attr_text, tb_path=log_save_path, age_split=cfg['AGE_SPLIT'])

    # Begin
    best_result = 1e5
    for epoch in range(cfg['EPOCH']):
        trainer.train_one_epoch(epoch, train_loader, optimizer)
        torch.cuda.empty_cache()
        if (epoch + 1) % cfg['EVAL_STEP'] == 0 or (epoch + 1) == cfg['EPOCH'] :
            result = evaluator.evaluate(epoch, val_loader)
            if result < best_result:
                is_best = True
                best_result = result
                save_checkpoint({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'acc': best_result,
                    }, fpath=os.path.join(log_save_path, 'checkpoint.pth.tar'))
            else:
                is_best = False
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                format(epoch, result, best_result, ' *' if is_best else ''))
            
def clip_ds_main(args):
    # load config
    with open(args.config, 'r') as file:
        cfg = yaml.safe_load(file)

    set_seed(cfg['SEED'])
    log_save_path = os.path.join(cfg['LOG_PATH'], args.log_name)
    
    if not os.path.exists(log_save_path):
        os.mkdir(log_save_path)
    sys.stdout = Logger(os.path.join(log_save_path, "log.txt"))
    print("==========\nArgs:{}\n==========".format(args))
    print(cfg)

    # Preparation
    train_loader, val_loader = get_data_weighted(cfg['BATCH_SIZE'],cfg['DATA_INFO'],cfg['DATA_PATH'],cfg['MODAL_SET'],cfg['NUM_WORKERS'],centers=cfg["CENTERS"],age=cfg["AGE"],is_mp=False)

    model = get_clip_ds_model(cfg['MODAL_SET'])
    optimizer = get_optimizer(model, cfg)
    trainer, evaluator = get_clip_ds_proceed(model,tb_path=log_save_path)

    # Begin
    best_result = 1e5
    for epoch in range(cfg['EPOCH']):
        trainer.train_one_epoch(epoch, train_loader, optimizer)
        torch.cuda.empty_cache()
        if (epoch + 1) % cfg['EVAL_STEP'] == 0 or (epoch + 1) == cfg['EPOCH'] :
            result = evaluator.evaluate(epoch, val_loader)
            if result < best_result:
                is_best = True
                best_result = result
                save_checkpoint({
                    'state_dict': model.state_dict(),
                    'epoch': epoch,
                    'acc': best_result,
                    }, fpath=os.path.join(log_save_path, 'checkpoint.pth.tar'))
                
            else:
                is_best = False
            print('\n * Finished epoch {:3d}  model ACC: {:3f}  best: {:3f}{}\n'.
                format(epoch, result, best_result, ' *' if is_best else ''))
            
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MMF')
    parser.add_argument('--config', type=str, default= './config/mare_config.yaml', help='Path to the YAML config file.')
    parser.add_argument('--log-name', type=str, default='default')
    parser.add_argument('--master-address', type=str, default='localhost')
    parser.add_argument('--master-port', type=str, default='12345')
    args = parser.parse_args()
    # world_size = torch.cuda.device_count()
    # mp.spawn(mp_main, args=(world_size, args), nprocs=world_size)
    # sp_main(args)
    # moe_main(args)
    # mmoe_main(args)
    # fusion_moe_main(args)
    # fusion_main(args)
    # fusion_moe_top1_main(args)
    # re_main(args)
    # mre_main(args)
    # are_main(args)
    mare_main(args)
    # clip_ds_main(args)