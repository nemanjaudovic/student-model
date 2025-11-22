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
from transformers import AutoTokenizer, set_seed, PreTrainedModel, PreTrainedTokenizer, get_cosine_schedule_with_warmup, get_cosine_with_hard_restarts_schedule_with_warmup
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
from src.utils import load_datasets_kd, overwrite_output_dir, pretrain_epoch, loss_fn, load_checkpoint, save_checkpoint, eval_pretrain, save_models, pretrain_epoch_with_noise, pretrain_epoch_ppo
from src.utils import save_checkpoint_ppo, load_checkpoint_ppo, pretrain_epoch_normal, pretrain_epoch_kd

from src.tokenizers.tokenization_esm import GTokenizer

from src.models.MoE_student.modeling_moe import PPOChooser, MoEStudentConfig, MoEStudentModel, MultiTeacherNT, MoEStudentModelForMLM, NT_V1_MS_teacher, NT_V2_500M_teacher, MoEStudentModelForMLMV2, GStudentModelForLM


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
        p.requires_grad = False
        if 'projection' in n:
            p.requires_grad = True

def setup_student(model):
     for n, p in model.named_parameters():
        p.requires_grad = True

def kd(config: DictConfig) -> None:
    try:
        # Set random seed and wandb
        set_seed(config.train.seed)
        init_wandb(config=config)

        # Load models
        tokenizer_teacher = AutoTokenizer.from_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_50M_MLM_student')
        tokenizer_student = GTokenizer.from_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_50M_MLM_student')
        moe_config = MoEStudentConfig(vocab_size=tokenizer_teacher.vocab_size)
        student_model = GStudentModelForLM(moe_config)
        teacher_model = NT_V2_500M_teacher(moe_config) #MultiTeacherNT(moe_config) 
        chooser = PPOChooser(moe_config)

        # checkpoint = torch.load('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/kd_pretrain_ppo/KD_pretrain_T=4_MLM_chunks_9999/checkpoint_epoch_1.pt', map_location='cpu')
        # student_model.load_state_dict(checkpoint['student_model_state_dict'])
        # teacher_model.load_state_dict(checkpoint['teacher_model_state_dict'])
        # chooser.load_state_dict(checkpoint['ppo_chooser_state_dict'])

        # del checkpoint

        setup_teacher(teacher_model)
        setup_student(student_model)
        setup_student(chooser)

        logger.info(student_model)
        logger.info(teacher_model)

        print_trainable_parameters(student_model)
        print("\n"+"*"*60 + "\n")
        print_trainable_parameters(teacher_model)
        print("\n" + "*"*60 + "\n")
        print_trainable_parameters(chooser)


        tokenizer_teacher.save_pretrained(config.paths.output_dir)

        dataset = utils.config.instantiate(registry.dataset, config.dataset, partial=True) # Functools partial object, Callable
        train_dataset, test_dataset, eval_dataset, data_collator = load_datasets_kd(dataset, config, tokenizer_teacher, tokenizer_student)
                
        # Save init model
        #overwrite_output_dir(student_model, teacher_model, config, logger) 

        # Initialize DDP - environment, models, datasets
        train_dataloader, test_dataloader, eval_dataloader = setup_ddp_training_ppo(student_model, teacher_model, chooser, 
                                                                                train_dataset, test_dataset, eval_dataset,  data_collator=data_collator,batch_size=config.train.batch_size, logger=logger)
        
        # Train loop
        device = get_device()
        
        # Set Optimizer and Scheduler
        optimizer = AdamW(list(student_model.parameters()) + list(teacher_model.parameters()), lr=config.train.learning_rate)

        total_training_steps = len(train_dataloader) * config.train.num_train_epochs / config.train.gradient_accumulation_steps
        num_warmup_steps = config.train.warmup_ratio * total_training_steps if config.train.warmup_ratio is not None else 0
        starting_epoch = 0
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_training_steps)
        #scheduler = get_cosine_with_hard_restarts_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_training_steps, num_cycles=2)

        # Set PPO optimizer
        optimizer_ppo = AdamW(chooser.parameters(), lr=config.train.ppo_lr)

        # Detect checkpoint
        if config.train.resume_from_checkpoint is not None:
            student_model, teacher_model, chooser, optimizer, optimizer_ppo, scheduler, last_epoch = load_checkpoint_ppo(config.train.resume_from_checkpoint,
                                                                                 student_model, teacher_model, chooser, optimizer, optimizer_ppo, scheduler, logger)
            starting_epoch = last_epoch + 1

        logger.info("Starting training")
        dist.barrier()

        if train_dataloader is not None and config.train.do_train:
            for epoch in range(starting_epoch, config.train.num_train_epochs):
                # pretrain_epoch_ppo(student_model=student_model, teacher_model=teacher_model, ppo_chooser=chooser, ppo_optimizer = optimizer_ppo,
                #                 train_dataloader=train_dataloader, val_dataloader=eval_dataloader, optimizer=optimizer,
                #                 scheduler=scheduler, device=device, loss_fn=loss_fn,
                #                 save_dir=config.paths.output_dir, epoch=epoch, accumulation_steps=config.train.gradient_accumulation_steps,
                #                 eval_steps=config.train.eval_steps, log_steps=config.train.log_steps, total_epochs=config.train.num_train_epochs,
                #                 config = config)
                # pretrain_epoch_normal(student_model=student_model, teacher_model=teacher_model, ppo_chooser=chooser, ppo_optimizer = optimizer_ppo,
                #                 train_dataloader=train_dataloader, val_dataloader=eval_dataloader, optimizer=optimizer,
                #                 scheduler=scheduler, device=device, loss_fn=loss_fn,
                #                 save_dir=config.paths.output_dir, epoch=epoch, accumulation_steps=config.train.gradient_accumulation_steps,
                #                 eval_steps=config.train.eval_steps, log_steps=config.train.log_steps, total_epochs=config.train.num_train_epochs,
                #                 config = config)
                pretrain_epoch_kd(student_model=student_model, teacher_model=teacher_model, ppo_chooser=chooser, ppo_optimizer = optimizer_ppo,
                                train_dataloader=train_dataloader, val_dataloader=eval_dataloader, optimizer=optimizer,
                                scheduler=scheduler, device=device, loss_fn=loss_fn,
                                save_dir=config.paths.output_dir, epoch=epoch, accumulation_steps=config.train.gradient_accumulation_steps,
                                eval_steps=config.train.eval_steps, log_steps=config.train.log_steps, total_epochs=config.train.num_train_epochs,
                                config = config)
                
                save_checkpoint_ppo(config.paths.output_dir, epoch, student_model, teacher_model, chooser, optimizer, optimizer_ppo, scheduler, logger)
                if hasattr(train_dataloader, 'resample'):
                    train_dataloader.resample()
                if hasattr(eval_dataloader, 'resample'):
                    eval_dataloader.resample() 


                                

    finally:
        if dist.is_initialized():
            distributed_cleanup()
        wandb.finish()
        logger.info("Cleaned DDP setup")



@hydra.main(config_path='configs', config_name='kd_pretrain.yaml', version_base=None)
def main(config: DictConfig):
    os.makedirs(config.paths.output_dir, exist_ok=True)
    os.makedirs(config.paths.logging_dir, exist_ok=True)
    config = process_config(config=config)
    init_logger(svr_name="Profesoooor", log_path=config.paths.logging_dir)
    kd(config)
    


if __name__ == "__main__":
    main()
