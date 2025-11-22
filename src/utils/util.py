from typing import Sequence, Mapping, Callable
from omegaconf import OmegaConf, ListConfig, DictConfig
import os
import wandb

from rich.tree import Tree
from rich.syntax import Syntax
from rich.pretty import Pretty
from rich.console import Console
from rich import print as rprint
import torch
import torch.nn as nn

from ..self_logger import is_main_process, logger

def is_list(x) -> bool:
    return isinstance(x, Sequence) and not isinstance(x, str)


def is_dict(x):
    return isinstance(x, Mapping)


def omegaconf_filter_keys(config: OmegaConf, fn: Callable =None) -> OmegaConf:
    """Filters configuration based on keys, if fn(key)==True keeping key
    """
    if fn is None:
        fn = lambda _: True
    if is_list(config):
        return ListConfig([omegaconf_filter_keys(subconfig, fn) for subconfig in config])
    elif is_dict(config):
        return DictConfig(
            {
                k: omegaconf_filter_keys(v, fn) for k, v in config.items() if fn(k)
            }
        )
    else:
        return config
    

def process_config(config: OmegaConf) -> DictConfig:
    config = omegaconf_filter_keys(config=config, fn=lambda k: not k.startswith("__"))
    OmegaConf.set_struct(config, False) # Enables adding new keys to config dynamically
    print_config(config, config.paths.output_dir, resolve=True, prefix='Test')
    return config


def print_config(config: DictConfig, save_dir: str, resolve: bool=True, prefix: str= 'train') -> None:
    style = 'dim'
    tree = Tree("CONFIG", style=style, guide_style=style)
    console = Console()

    fields = config.keys()
    for field in fields:
        branch = tree.add(field, style=style, guide_style=style)
        config_section = config.get(field)
        branch_content = str(config_section)

        if isinstance(config_section, DictConfig):
            branch_content = OmegaConf.to_yaml(config_section, resolve=resolve)

        branch.add(Syntax(branch_content, 'yaml'))

    if is_main_process():
        rprint(tree)
        if os.path.exists(save_dir):
            config_name = prefix + '_config_tree.txt'
            with open(os.path.join(save_dir, config_name), 'w') as fp:
                fp.write(OmegaConf.to_yaml(config, resolve=resolve))

def model_size_bytes(model: torch.nn.Module):
    param_size  = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return param_size + buffer_size


def print_trainable_parameters(model: nn.Module) -> None:
    total = 0
    trainable = 0
    m = 1000000

    for n, p in model.named_parameters():
        total += p.numel()

        if p.requires_grad:
            trainable += p.numel()
            logger.info(f"Optimizer parameter({p.dtype}) <--> {n} : {p.shape}")

    logger.info(f"Parameters <---> Total: {total / m:.6f}M <--> Trainable {trainable / m:.6f}M <--> Percentage {trainable/total:.5f} ")
    logger.info(f"Model memory <-----> {model_size_bytes(model) / 1024 ** 2:.2f}MB")


def init_wandb(config: DictConfig) -> None:
    """config: full config of run"""
    if is_main_process():
        api_key = config.wandb.pop("api_key", None)
        if api_key is not None:
            wandb.login(key=api_key)
        wandb.init(**config.wandb)
        wandb.config.update({
            "_config": OmegaConf.to_object(config)
        })


def assert_same_tokenizers(student_tokenizer, teacher_tokenizer) -> bool:
    """Check if two tokenizers are same"""
    if student_tokenizer.vocab_size != teacher_tokenizer.vocab_size:
        return False
    if student_tokenizer.model_max_length != teacher_tokenizer.model_max_length:
        return False
    if type(student_tokenizer) != type(teacher_tokenizer):
        return False
    if student_tokenizer.pad_token_id != teacher_tokenizer.pad_token_id:
        return False
    if student_tokenizer.vocab_size != teacher_tokenizer.vocab_size:
        return False
    if student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        return False
    
    del teacher_tokenizer
    return True

            