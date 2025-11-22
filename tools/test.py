import os
import pickle
import sys
import json
from typing import Tuple

import torch
import wandb
import numpy as np
import scipy
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hydra
from omegaconf import OmegaConf, DictConfig
import transformers
from transformers import AutoTokenizer, set_seed, PreTrainedModel, PreTrainedTokenizer, get_cosine_schedule_with_warmup
from safetensors.torch import load_file, save_file
from safetensors import safe_open

from torch.utils.data import DataLoader, Dataset
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.adamw import AdamW
import gc

from src.self_logger import logger, init_logger
from src import utils
from src.utils import registry
from src.utils import auto_map, process_config, print_config, print_trainable_parameters, is_main_process, init_wandb, assert_same_tokenizers
from src.utils import distributed_cleanup, setup_ddp_training_ppo, get_device
from src.utils import load_datasets, overwrite_output_dir, pretrain_epoch, loss_fn, load_checkpoint, save_checkpoint, eval_pretrain, save_models, pretrain_epoch_with_noise, pretrain_epoch_ppo
from src.utils import save_checkpoint_ppo, load_checkpoint_ppo, pretrain_epoch_normal
from src.models.esm2.modeling_esm_nt_v2 import EsmConfig, EsmForMaskedLM
from src.models.MoE_student.modeling_moe import PPOChooser, MoEStudentConfig, MoEStudentModel, MultiTeacherNT, MoEStudentModelForMLM, MoEStudentModelForMLMV2, GStudentModelForLM
from icecream import ic

def auto_map_model(basic_model: DictConfig) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Returns initialized model based on provided config"""
    partial_tokenizer = auto_map(basic_model.AutoTokenizer, partial=True) # Partial tokenizer, object of functools.parrtial class
    tokenizer = partial_tokenizer.func.from_pretrained(basic_model.tokenizer_config_dir) # partial_tokenizer.func is function that functools.partial object calls, in this case it is actual class(for example PreTrainedTokenizer)

    config_fn = auto_map(basic_model.AutoConfig, partial=True) # This is functools.partial object 
    basic_model.model_config.vocab_size = tokenizer.vocab_size
    model_config = config_fn(**OmegaConf.to_object(basic_model.model_config)) # Actual constructor
    model = auto_map(basic_model.AutoModel, partial=True)(model_config)

    if hasattr(model, "set_tokenizer"):
        model.set_tokenizer(tokenizer)
    print_trainable_parameters(model=model)

    return model, tokenizer

def auto_map_teacher_model(basic_model: DictConfig, student_hidden_size=512) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Returns initialized model based on provided config"""
    partial_tokenizer = auto_map(basic_model.AutoTokenizer, partial=True) # Partial tokenizer, object of functools.parrtial class
    tokenizer = partial_tokenizer.func.from_pretrained(basic_model.tokenizer_config_dir) # partial_tokenizer.func is function that functools.partial object calls, in this case it is actual class(for example PreTrainedTokenizer)

    config_fn = auto_map(basic_model.AutoConfig, partial=True) # This is functools.partial object 
    basic_model.model_config.vocab_size = tokenizer.vocab_size
    model_config = config_fn(**OmegaConf.to_object(basic_model.model_config)) # Actual constructor
    model = auto_map(basic_model.AutoModel, partial=True)(model_config, student_hidden_size)

    if hasattr(model, "set_tokenizer"):
        model.set_tokenizer(tokenizer)

    state_dict = model.state_dict()

    if basic_model.saved_model_dir is not None and os.path.exists(basic_model.saved_model_dir):
        with safe_open(os.path.join(basic_model.saved_model_dir, 'teacher_model.safetensors'), framework='pt') as f:
            keys = list(f.keys())
            for key in keys:
                if key in state_dict:
                    state_dict[key] = f.get_tensor(key)

    model.load_state_dict(state_dict, strict=False)

    for name, parameter in model.named_parameters():
        if 'projection' not in name:
            parameter.requires_grad = False
        
    print_trainable_parameters(model=model)
    return model, tokenizer

def auto_map_student_model(basic_model: DictConfig) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Returns initialized model based on provided config"""
    partial_tokenizer = auto_map(basic_model.AutoTokenizer, partial=True) # Partial tokenizer, object of functools.parrtial class
    tokenizer = partial_tokenizer.func.from_pretrained(basic_model.tokenizer_config_dir) # partial_tokenizer.func is function that functools.partial object calls, in this case it is actual class(for example PreTrainedTokenizer)

    config_fn = auto_map(basic_model.AutoConfig, partial=True) # This is functools.partial object 
    basic_model.model_config.vocab_size = tokenizer.vocab_size
    model_config = config_fn(**OmegaConf.to_object(basic_model.model_config)) # Actual constructor
    model = auto_map(basic_model.AutoModel, partial=True)(model_config)

    model_weights = load_file(os.path.join(basic_model.saved_model_dir, 'student_model.safetensors'))
    model.load_state_dict(model_weights)

    if hasattr(model, "set_tokenizer"):
        model.set_tokenizer(tokenizer)
    print_trainable_parameters(model=model)

    if model_config.torch_dtype != model.dtype:
        model.to(model_config.torch_dtype)
        logger.warning("model dtype from {} to {}".format(model.dtype, model.config.torch_dtype))

    return model, tokenizer

def auto_map_pretrained_model(basic_model: DictConfig) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Returns initialized pretrained model and tokenizer"""
    assert basic_model.get('saved_model_dir', None) is not None, "Provide path to directory with model and tokenizer"
    partial_tokenizer = auto_map(basic_model.AutoTokenizer, partial=True) # Partial tokenizer, object of functools.parrtial class
    tokenizer = partial_tokenizer.func.from_pretrained(basic_model.saved_model_dir, ignore_mismatched_sizes=True) # partial_tokenizer.func is function that functools.partial object calls, in this case it is actual class(for example PreTrainedTokenizer)

    partial_model = auto_map(basic_model.AutoModel, partial=True)
    model = partial_model.func.from_pretrained(basic_model.saved_model_dir)

    # Assert that model and tokenizer have the same vocab size
    model_config_path = os.path.join(basic_model.saved_model_dir , 'config.json')
    with open(model_config_path, 'r') as f:
        data = json.load(f)
        vsm = data.get('vocab_size', None)
        vst = tokenizer.vocab_size
        assert vsm is not None, "A model must have vocab size in the config"
        assert vsm==vst, "Model and tokenizer must have same vocab size"

    if hasattr(model, "set_tokenizer"):
        model.set_tokenizer(tokenizer)
    print_trainable_parameters(model=model)

    return model, tokenizer

def setup_teacher(model):
    for n, p in model.named_parameters():
        if 'projection' not in n:
            p.requires_grad = False
        else:
            p.requires_grad = True

def setup_student(model):
     for n, p in model.named_parameters():
        p.requires_grad = True

def kd(config: DictConfig) -> None:
    try:
        # Set random seed and wandb
        set_seed(config.train.seed)
        #init_wandb(config=config)

        # Load models
        tokenizer = AutoTokenizer.from_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_50M_MLM_student')
        moe_config = MoEStudentConfig(vocab_size=tokenizer.vocab_size)
        student_model = GStudentModelForLM(moe_config)
        with open('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_500M_ms_MLM/config.json', 'r') as f:
                config_dict = json.load(f)
        nt_ms_v2_50_config = EsmConfig(**config_dict)
        nt50m = EsmForMaskedLM(nt_ms_v2_50_config)
        weights_path = '/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_500M_ms_MLM/model.safetensors'
        weights = load_file(weights_path)
        nt50m.load_state_dict(weights)

        checkpoint = torch.load('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/kd_pretrain_GStudent/GStudent_Pretain_kd_final_chunks_9999/checkpoint_epoch_32.pt', map_location='cpu')
        student_model.load_state_dict(checkpoint['student_model_state_dict'])
        # teacher_model.load_state_dict(checkpoint['teacher_model_state_dict'])
        # chooser.load_state_dict(checkpoint['ppo_chooser_state_dict'])

        del checkpoint

        nt50m.to('cuda')
        student_model.to('cuda')

        dataset = utils.config.instantiate(registry.dataset, config.dataset, partial=True) # Functools partial object, Callable
        train_dataset, test_dataset, eval_dataset, data_collator = load_datasets(dataset, config, tokenizer)

        dataloader = DataLoader(dataset=eval_dataset, batch_size=config.train.batch_size, collate_fn=data_collator, shuffle=True)

        local_mlm_loss_student = None
        local_mlm_loss_nt50m = None
        local_num_samples = torch.tensor(0).to('cuda')
        nt50m.eval()
        student_model.eval()
        prev_counts = None

        device = 'cuda'
        with torch.no_grad():

            for idx, batch in tqdm(enumerate(dataloader), desc=f"validation", unit=f"Batch", total=len(dataloader)):
                for k, v in batch.items():
                    batch[k] = v.to(device)

                student_mlm_loss, _, _ = student_model(batch['input_ids'], batch['labels'])
                nt_mlm_loss= nt50m(input_ids=batch['input_ids'], labels=batch['labels']).loss

                
                    
                if local_mlm_loss_student is None:
                    local_mlm_loss_student = student_mlm_loss
                    local_mlm_loss_nt50m = nt_mlm_loss
                else:
                    local_mlm_loss_student += student_mlm_loss
                    local_mlm_loss_nt50m += nt_mlm_loss


                local_num_samples += batch['input_ids'].size(0)
            
            total_mlm_loss_student = local_mlm_loss_student.item() / local_num_samples.item()
            total_mlm_loss_nt50m = local_mlm_loss_nt50m.item() / local_num_samples.item()


            ic(total_mlm_loss_nt50m)
            ic(total_mlm_loss_student)
            

                                

    finally:
        if dist.is_initialized():
            distributed_cleanup()
        wandb.finish()
        logger.info("Cleaned DDP setup")



@hydra.main(config_path='../configs', config_name='kd_pretrain.yaml', version_base=None)
def main(config: DictConfig):
    os.makedirs(config.paths.output_dir, exist_ok=True)
    os.makedirs(config.paths.logging_dir, exist_ok=True)
    config = process_config(config=config)
    init_logger(svr_name="Profesoooor", log_path=config.paths.logging_dir)
    kd(config)
    


if __name__ == "__main__":
    main()
