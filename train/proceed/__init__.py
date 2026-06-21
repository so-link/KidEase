from .trainers import Trainer, MoeTrainer, FusionMoeTrainer, FusionTrainer, Fusion_Moe_Top1_Trainer, Fusion_Moe_Top1_Trainer2, RE_Trainer, MRE_Trainer, ARE_Trainer, MARE_Trainer, Clip_ds_Trainer
from .evaluators import Evaluator, RE_Evaluator, MRE_Evaluator, ARE_Evaluator, MARE_Evaluator, Clip_ds_Evaluator

def get_proceed(model, gpu_id, tb_path, is_mp):
    # Single Modality Trainer and Evaluator
    trainer = Trainer(model, gpu_id, tb_path, is_mp)
    evaluator = Evaluator(model, gpu_id, tb_path, is_mp)
    
    return trainer, evaluator

def get_proceed_moe(moe_num, save_path):
    moe_trainer = MoeTrainer(moe_num, save_path)
    return moe_trainer

def get_proceed_fusion_moe(model, save_path):
    moe_trainer = FusionMoeTrainer(model, save_path)
    return moe_trainer

def get_proceed_fusion(model, save_path):
    moe_trainer = FusionTrainer(model, save_path)
    return moe_trainer

def get_proceed_fusion_moe_top1(model, save_path):
    moe_trainer = Fusion_Moe_Top1_Trainer2(model, save_path)
    return moe_trainer

def get_re_proceed(model, tb_path, aux_weight=0.01):
    trainer = RE_Trainer(model, tb_path, aux_weight)
    evaluator = RE_Evaluator(model, tb_path)
    return trainer, evaluator

def get_mre_proceed(model, tb_path):
    trainer = MRE_Trainer(model, tb_path)
    evaluator = MRE_Evaluator(model, tb_path)
    return trainer, evaluator

def get_are_proceed(model, clip_model, attr_text, tb_path, aux_weight=0.01, age_split=False):
    trainer = ARE_Trainer(model, clip_model, attr_text, tb_path, aux_weight, age_split)
    evaluator = ARE_Evaluator(model, clip_model, attr_text, tb_path, age_split)
    return trainer, evaluator

def get_mare_proceed(model, clip_model, attr_text, tb_path, age_split=False):
    trainer = MARE_Trainer(model, clip_model, attr_text, tb_path, age_split)
    evaluator = MARE_Evaluator(model, clip_model, attr_text, tb_path, age_split)
    return trainer, evaluator

def get_clip_ds_proceed(model, tb_path):
    trainer = Clip_ds_Trainer(model, tb_path)
    evaluator = Clip_ds_Evaluator(model, tb_path)
    return trainer, evaluator


