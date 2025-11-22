import os
import pickle
import sys
import json
from typing import Tuple

import torch
import wandb
import numpy as np
import scipy
import xgboost as xgb
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hydra
from omegaconf import OmegaConf, DictConfig
import transformers
from transformers import AutoTokenizer, set_seed, PreTrainedModel, PreTrainedTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel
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
from src.utils import distributed_cleanup, setup_ddp_training, get_device
from src.utils import load_datasets, overwrite_output_dir, pretrain_epoch, loss_fn, load_checkpoint, save_checkpoint, eval_pretrain, save_models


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
        if 'projection' not in name or 'classifier' not in name:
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

    model_weights = load_file(os.path.join(basic_model.saved_model_dir, 'model.safetensors'))
    model.load_state_dict(model_weights)

    if hasattr(model, "set_tokenizer"):
        model.set_tokenizer(tokenizer)
    print_trainable_parameters(model=model)

    if model_config.torch_dtype != model.dtype:
        model.to(model_config.torch_dtype)
        logger.warning("model dtype from {} to {}".format(model.dtype, model.config.torch_dtype))

    return model, tokenizer

def auto_map_pretrained_model(basic_model: DictConfig) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Returns initialized model based on provided config"""
    partial_tokenizer = auto_map(basic_model.AutoTokenizer, partial=True) # Partial tokenizer, object of functools.parrtial class
    tokenizer = partial_tokenizer.func.from_pretrained(basic_model.tokenizer_config_dir) # partial_tokenizer.func is function that functools.partial object calls, in this case it is actual class(for example PreTrainedTokenizer)

    config_fn = auto_map(basic_model.AutoConfig, partial=True) # This is functools.partial object 
    basic_model.model_config.vocab_size = tokenizer.vocab_size
    model_config = config_fn(**OmegaConf.to_object(basic_model.model_config)) # Actual constructor
    model = auto_map(basic_model.AutoModel, partial=True)(model_config)

    if hasattr(model, "set_tokenizer"):
        model.set_tokenizer(tokenizer)

    state_dict = model.state_dict()
    pretrained_weights = []
    new_weights = []

    if basic_model.saved_model_dir is not None and os.path.exists(basic_model.saved_model_dir):
        with safe_open(os.path.join(basic_model.saved_model_dir, 'student_model.safetensors'), framework='pt') as f:
            keys = list(f.keys())
            for key in keys:
                if key in state_dict:
                    state_dict[key] = f.get_tensor(key)
                    pretrained_weights.append(key)

    for key in state_dict.keys():
        if key not in pretrained_weights:
            new_weights.append(key)

    logger.info(f"Newly initialized weights: {new_weights}")

    model.load_state_dict(state_dict, strict=False)
    print_trainable_parameters(model=model)

    return model, tokenizer


def kd(config: DictConfig) -> None:
    try:
        # Set random seed and wandb
        set_seed(config.train.seed)
        init_wandb(config=config)

        # Load models
        student_model, tokenizer = auto_map_pretrained_model(config.basic_model_student)
        teacher_model, tok = auto_map_teacher_model(config.basic_model_teacher)

        logger.info(student_model)
        logger.info(teacher_model)

        # Check if loaded tokenizers are same
        assert assert_same_tokenizers(tokenizer, tok), "Loaded tokenizers are not the same"

        tokenizer.save_pretrained(config.paths.output_dir)

        dataset = utils.config.instantiate(registry.dataset, config.dataset, partial=True) # Functools partial object, Callable
        train_dataset, test_dataset, eval_dataset, data_collator = load_datasets(dataset, config, tokenizer)
                
        # Save init model
        overwrite_output_dir(student_model, teacher_model, config, logger) 

        # Initialize DDP - environment, models, datasets
        train_dataloader, test_dataloader, eval_dataloader = setup_ddp_training(student_model, teacher_model,
                                                                                train_dataset, test_dataset, eval_dataset,  data_collator=data_collator,batch_size=config.train.batch_size, logger=logger)
        
        # Train loop
        teacher_model.eval()
        student_model.train()
        device = get_device()
        
        # Set Optimizer and Scheduler
        optimizer = AdamW(list(student_model.parameters()) + list(teacher_model.parameters()), lr=config.train.learning_rate)

        total_training_steps = len(train_dataloader) * config.train.num_train_epochs / config.train.gradient_accumulation_steps
        num_warmup_steps = config.train.warmup_ratio * total_training_steps if config.train.warmup_ratio is not None else 0
        starting_epoch = 0
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_training_steps)

        # Detect checkpoint
        if config.train.resume_from_checkpoint is not None:
            assert os.path.exists('config.train.resume_from_checkpoint')
            student_model, teacher_model, optimizer, scheduler, last_epoch = load_checkpoint(config.train.resume_from_checkpoint,
                                                                                 student_model, teacher_model, optimizer, scheduler, logger)
            starting_epoch = last_epoch + 1


        # Setup peft 
        if config.peft_model.peft is not None:
            lora_config = LoraConfig(
                **OmegaConf.to_object(config.peft_model.peft),
                # inference_mode=True
            )
            logger.info("lora config: ", config.peft_model.peft)
            # model = PeftModelForSequenceClassification(model, lora_config)
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

        # Setting pretrained adapter for model
        if config.peft_model.adapter_path is not None:
            assert config.peft_model.peft is None, "For using finetuned model, model must have original pretrained encoder, not LoRA model with new weights"
            model = PeftModel.from_pretrained(model, config.peft_model.adapter_path)
            logger.info(f"Using active adapter: {model.active_adapter}")


        if train_dataloader is not None and config.train.do_train:
            for epoch in range(starting_epoch, config.train.num_train_epochs):
                pretrain_epoch(student_model=student_model, teacher_model=teacher_model,
                                train_dataloader=train_dataloader, val_dataloader=eval_dataloader, optimizer=optimizer,
                                scheduler=scheduler, device=device, loss_fn=loss_fn,
                                save_dir=config.paths.output_dir, epoch=epoch, accumulation_steps=config.train.gradient_accumulation_steps,
                                eval_steps=config.train.eval_steps, log_steps=config.train.log_steps)
                
                save_checkpoint(config.paths.output_dir, epoch, student_model, teacher_model, optimizer, scheduler, logger)
                save_models(student_model, teacher_model, epoch, config, logger)


                                

    finally:
        wandb.finish()
        if dist.is_initialized():
            distributed_cleanup()
        logger.info("Cleaned DDP setup")



@hydra.main(config_path='configs', config_name='kd_finetune.yaml', version_base=None)
def main(config: DictConfig):
    os.makedirs(config.paths.output_dir, exist_ok=True)
    os.makedirs(config.paths.logging_dir, exist_ok=True)
    config = process_config(config=config)
    init_logger(svr_name="Profesoooor", log_path=config.paths.logging_dir)
    kd(config)
    


if __name__ == "__main__":
    main()
