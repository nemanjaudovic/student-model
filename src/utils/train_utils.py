from transformers import PreTrainedModel, PreTrainedTokenizer
from typing import Tuple, Optional, Any, Callable, Dict, List
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import json
from safetensors.torch import save_file
from torch.optim import Optimizer
from tqdm import tqdm
import torch
from torch import Tensor
import wandb
from icecream import ic

import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import softmax
from transformers import get_cosine_schedule_with_warmup
import torch.distributed as dist

from sklearn.metrics import f1_score, matthews_corrcoef, accuracy_score, recall_score, precision_score, roc_auc_score, confusion_matrix
from ..self_logger import logger, is_main_process


def load_datasets_kd(dataset, config, tokenizer_teacher: PreTrainedTokenizer, tokenizer_student: PreTrainedTokenizer) -> Tuple[Optional[Dataset], Optional[Dataset], Optional[Dataset], Optional[Any]]:
    train_dataset, test_dataset, eval_dataset = None, None, None

    if config.dataset.train_split is not None:
        train_dataset = dataset(
            tokenizer_teacher=tokenizer_teacher,
            tokenizer_student=tokenizer_student,
            split=config.dataset.train_split,
        )
        data_collator = train_dataset.data_collator

    if config.dataset.test_split is not None:
        test_dataset = dataset(
            tokenizer_teacher=tokenizer_teacher,
            tokenizer_student=tokenizer_student,
            split=config.dataset.test_split,
        )
        data_collator = test_dataset.data_collator

    if config.dataset.val_split is not None:
        eval_dataset = dataset(
            tokenizer_teacher=tokenizer_teacher,
            tokenizer_student=tokenizer_student,
            split=config.dataset.val_split,
        )
        data_collator = eval_dataset.data_collator

    return train_dataset, test_dataset, eval_dataset, data_collator


def load_datasets(dataset, config, tokenizer_teacher: PreTrainedTokenizer) -> Tuple[Optional[Dataset], Optional[Dataset], Optional[Dataset], Optional[Any]]:
    train_dataset, test_dataset, eval_dataset = None, None, None

    if config.dataset.train_split is not None:
        train_dataset = dataset(
            tokenizer=tokenizer_teacher,
            split=config.dataset.train_split,
        )
        data_collator = train_dataset.data_collator

    if config.dataset.test_split is not None:
        test_dataset = dataset(
            tokenizer=tokenizer_teacher,
            split=config.dataset.test_split,
        )
        data_collator = test_dataset.data_collator

    if config.dataset.val_split is not None:
        eval_dataset = dataset(
            tokenizer=tokenizer_teacher,
            split=config.dataset.val_split,
        )
        data_collator = eval_dataset.data_collator

    return train_dataset, test_dataset, eval_dataset, data_collator


def overwrite_output_dir(student_model: PreTrainedModel, teacher_model: PreTrainedModel, config, logger) -> None:
    if config.train.overwrite_output_dir:

        save_path_weights_student = os.path.join(config.paths.output_dir, 'student_model.safetensors')
        save_path_config_student = os.path.join(config.paths.output_dir, 'student_config.json')
        save_file(student_model.state_dict(), save_path_weights_student)
        with open(save_path_config_student, 'w') as f:
            json.dump(student_model.config.to_dict(), f, indent=4)

        save_path_weights_teacher = os.path.join(config.paths.output_dir, 'teacher_model.safetensors')
        save_path_config_teacher = os.path.join(config.paths.output_dir, 'teacher_config.json')
        save_file(teacher_model.state_dict(), save_path_weights_teacher)
        with open(save_path_config_teacher, 'w') as f:
            json.dump(teacher_model.config.to_dict(), f, indent=4)
        
        logger.info("save init model in {}".format(config.paths.output_dir))
        return
    else:
        return
    

def save_models(student_model: PreTrainedModel, teacher_model: PreTrainedModel, epoch, config, logger) -> None:
    if is_main_process():

        root_dir = os.path.join(config.paths.output_dir, f"epoch_{epoch}")
        if not os.path.exists(root_dir):
            os.makedirs(root_dir)

        save_path_weights_student = os.path.join(root_dir, 'student_model.safetensors')
        save_path_config_student = os.path.join(root_dir, 'student_config.json')

        save_file(student_model.state_dict(), save_path_weights_student)
        with open(save_path_config_student, 'w') as f:
            json.dump(student_model.config.to_dict(), f, indent=4)

        save_path_weights_teacher = os.path.join(root_dir, 'teacher_model.safetensors')
        save_path_config_teacher = os.path.join(root_dir, 'teacher_config.json')

        save_file(teacher_model.state_dict(), save_path_weights_teacher)
        with open(save_path_config_teacher, 'w') as f:
            json.dump(teacher_model.config.to_dict(), f, indent=4)
        
        logger.info("Saved models in {}".format(root_dir))
    



def att_los(student_hooks: Dict[str, Tensor], teacher_hooks: Dict[str, Tensor]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:

    student_att_f = student_hooks['attention_first']
    teacher_att_f = teacher_hooks['attention_first']

    student_att_b = student_hooks['attention_bot']
    teacher_att_b = teacher_hooks['attention_bot']

    student_att_m = student_hooks['attention_mid']
    teacher_att_m = teacher_hooks['attention_mid']

    stuent_att_l = student_hooks['attention_last']
    teacher_att_l = teacher_hooks['attention_last']

    mse_loss_fn = nn.MSELoss()

    att_f_loss = mse_loss_fn(student_att_f, teacher_att_f) * 50
    att_b_loss = mse_loss_fn(student_att_b, teacher_att_b) * 10
    att_m_loss = mse_loss_fn(student_att_m, teacher_att_m) * 5
    att_l_loss = mse_loss_fn(stuent_att_l, teacher_att_l) 

    return att_f_loss, att_b_loss, att_m_loss, att_l_loss

def emb_loss(student_hooks: Dict[str, Tensor], teacher_hooks: Dict[str, Tensor]) -> Tensor:
    
    student_emb = student_hooks['embedding_word']
    teacher_emb = teacher_hooks['embedding_word']

    mse_loss_fn = nn.MSELoss()

    return mse_loss_fn(student_emb, teacher_emb)

def lin_loss(student_hooks: Dict[str, Tensor], teacher_hooks: Dict[str, Tensor]) -> Tuple[Tensor, Tensor, Tensor, Tensor]:

    student_lin_f = student_hooks['layer_output_first']
    teacher_lin_f = teacher_hooks['layer_output_first']

    student_lin_b = student_hooks['layer_output_bot']
    teacher_lin_b = teacher_hooks['layer_output_bot']

    student_lin_m = student_hooks['layer_output_mid']
    teacher_lin_m = teacher_hooks['layer_output_mid']

    student_lin_l = student_hooks['layer_output_last']
    teacher_lin_l = teacher_hooks['layer_output_last']

    mse_loss_fn = nn.MSELoss()

    lin_loss_f = mse_loss_fn(student_lin_f, teacher_lin_f)
    lin_loss_b = mse_loss_fn(student_lin_b, teacher_lin_b) / 5.0
    lin_loss_m = mse_loss_fn(student_lin_m, teacher_lin_m) / 10.0
    lin_loss_l = mse_loss_fn(student_lin_l, teacher_lin_l) / 300.0 

    return lin_loss_f, lin_loss_b, lin_loss_m, lin_loss_l
    
    

def loss_fn(student_hooks: Dict[str, Tensor], teacher_hooks: Dict[str, Tensor]) -> Tuple:
    # outputs_dict = {
        #     "attention_0": q0,
        #     "attention_last": ql,
        #     "embedding_word": k0,
        #     "layer_output_0": kl,
        #     "layer_output_last": v0,
        
        # }

        att_f_loss, att_b_loss, att_m_loss, att_l_loss = att_los(student_hooks, teacher_hooks)
        e_loss = emb_loss(student_hooks, teacher_hooks)
        lin_loss_f, lin_loss_b, lin_loss_m, lin_loss_l = lin_loss(student_hooks, teacher_hooks)

        return att_f_loss, att_b_loss, att_m_loss, att_l_loss, e_loss, lin_loss_f, lin_loss_b, lin_loss_m, lin_loss_l


def save_checkpoint(save_dir: str, epoch: int, student_model: nn.Module, teacher_model: nn.Module, optimizer: Optimizer, scheduler, logger) -> None:
    if is_main_process():

        checkpoint = {
            'epoch': epoch,
            'student_model_state_dict': student_model.state_dict(),
            'teacher_model_state_dict': teacher_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict()


        }
        save_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, save_path)
        logger.info(f"Checkpoint {epoch} saved in {save_path}") 


def save_checkpoint_ppo(save_dir: str, epoch: int, student_model: nn.Module, teacher_model: nn.Module, ppo_chooser: nn.Module, optimizer: Optimizer, ppo_optimizer, scheduler, logger) -> None:
    if is_main_process():

        checkpoint = {
            'epoch': epoch,
            'student_model_state_dict': student_model.state_dict(),
            'teacher_model_state_dict': teacher_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'ppo_chooser_state_dict':ppo_chooser.state_dict(),
            'ppo_optimizer_state_dict': ppo_optimizer.state_dict()
        }
        save_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, save_path)
        logger.info(f"Checkpoint {epoch} saved in {save_path}") 

def save_checkpoint_kd(save_dir: str, epoch: int, student_model: nn.Module, teacher_model: nn.Module, optimizer: Optimizer, scheduler, logger) -> None:
    if is_main_process():

        checkpoint = {
            'epoch': epoch,
            'student_model_state_dict': student_model.state_dict(),
            'teacher_model_state_dict': teacher_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }
        save_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, save_path)
        logger.info(f"Checkpoint {epoch} saved in {save_path}") 

def get_grad_norm(model: nn.Module) -> float:
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    return total_norm


def load_checkpoint(ckpt_path: str, student_model: nn.Module, teacher_model: nn.Module, optimizer: Optimizer, scheduler, logger) -> Tuple:
    checkpoint = torch.load(ckpt_path)
    student_model.load_state_dict(checkpoint['student_model_state_dict'])
    teacher_model.load_state_dict(checkpoint['teacher_model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    logger.info(f"Loaded checkpoint from {ckpt_path}")
    logger.info(f"Resuming training from epoch {epoch+1}")
    return student_model, teacher_model, optimizer, scheduler, epoch


def load_checkpoint_ppo(ckpt_path: str, epoch: int, student_model: nn.Module, teacher_model: nn.Module, ppo_chooser: nn.Module, optimizer: Optimizer, ppo_optimizer, scheduler, logger) -> Tuple:
    checkpoint = torch.load(ckpt_path)
    student_model.load_state_dict(checkpoint['student_model_state_dict'])
    teacher_model.load_state_dict(checkpoint['teacher_model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    ppo_chooser.load_state_dict(checkpoint['ppo_chooser_state_dict'])
    ppo_optimizer.load_state_dict(checkpoint['ppo_optimizer_state_dict'])
    logger.info(f"Loaded checkpoint from {ckpt_path}")
    logger.info(f"Resuming training from epoch {epoch+1}")
    return student_model, teacher_model, ppo_chooser, optimizer, ppo_optimizer, scheduler, epoch

def load_checkpoint_kd(ckpt_path: str, epoch: int, student_model: nn.Module, teacher_model: nn.Module, optimizer: Optimizer, scheduler, logger) -> Tuple:
    checkpoint = torch.load(ckpt_path)
    student_model.load_state_dict(checkpoint['student_model_state_dict'])
    teacher_model.load_state_dict(checkpoint['teacher_model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    logger.info(f"Loaded checkpoint from {ckpt_path}")
    logger.info(f"Resuming training from epoch {epoch+1}")
    return student_model, teacher_model, optimizer, scheduler, epoch


def load_checkpoint(ckpt_path: str, student_model: nn.Module, teacher_model: nn.Module, optimizer: Optimizer, scheduler, logger) -> Tuple:
    checkpoint = torch.load(ckpt_path)
    student_model.load_state_dict(checkpoint['student_model_state_dict'])
    teacher_model.load_state_dict(checkpoint['teacher_model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    logger.info(f"Loaded checkpoint from {ckpt_path}")
    logger.info(f"Resuming training from epoch {epoch+1}")
    return student_model, teacher_model, optimizer, scheduler, epoch


def log_to_wandb_train_pretrain(avg_loss, mlm_loss, avg_att_f_loss, avg_att_b_loss, avg_att_m_loss, avg_att_l_loss, avg_kd_loss, avg_e_loss, avg_lin_f_loss, avg_lin_b_loss, avg_lin_m_loss, avg_lin_l_loss, teacher_mlm_loss,  lr, grad_norm) -> None:
    log = {
        'train/avg_total_loss': avg_loss,
        'train/mlm_loss': mlm_loss,
        'train/avg_att_f_loss': avg_att_f_loss,
        'train/avg_att_b_loss': avg_att_b_loss,
        'train/avg_att_m_loss': avg_att_m_loss,
        'train/avg_att_l_loss': avg_att_l_loss,
        'train/avg_kd_loss': avg_kd_loss,
        'train/avg_emb_loss': avg_e_loss,
        'train/avg_lin_f_loss': avg_lin_f_loss,
        'train/avg_lin_b_loss': avg_lin_b_loss,
        'train/avg_lin_m_loss': avg_lin_m_loss,
        'train/avg_lin_l_loss': avg_lin_l_loss,
        'train/teacher_mlm_loss': teacher_mlm_loss,
        'train/learning_rate': lr,
        'train/grad_norm': grad_norm
    }
    wandb.log(log)
    return 


def log_to_wandb_eval_pretrain(avg_loss, mlm_loss, avg_att_f_loss, avg_att_b_loss, avg_att_m_loss, avg_att_l_loss, avg_kd_loss, avg_e_loss, avg_lin_f_loss, avg_lin_b_loss, avg_lin_m_loss, avg_lin_l_loss, teacher_mlm_loss) -> None:
    log = {
        'eval/avg_total_loss': avg_loss,
        'eval/mlm_loss': mlm_loss,
        'eval/avg_att_f_loss': avg_att_f_loss,
        'eval/avg_att_b_loss': avg_att_b_loss,
        'eval/avg_att_m_loss': avg_att_m_loss,
        'eval/avg_att_l_loss': avg_att_l_loss,
        'eval/avg_kd_loss': avg_kd_loss,
        'eval/avg_emb_loss': avg_e_loss,
        'eval/avg_lin_f_loss': avg_lin_f_loss,
        'eval/avg_lin_b_loss': avg_lin_b_loss,
        'eval/avg_lin_m_loss': avg_lin_m_loss,
        'eval/avg_lin_l_loss': avg_lin_l_loss,
        'eval/teacher_mlm_loss': teacher_mlm_loss,
    }
    wandb.log(log)
    return 


    



def pretrain_epoch(student_model: nn.Module, teacher_model: nn.Module, train_dataloader: DataLoader, val_dataloader: DataLoader, optimizer: Optimizer, scheduler,
                 loss_fn: Callable, device: str, epoch:int, save_dir:str = None, loss_weights = None, accumulation_steps: int = None, eval_steps: int = None,
                 log_steps: int = None, total_epochs:int = None, config = None) -> None:
    train_dataloader.sampler.set_epoch(epoch)

    total_loss = 0.0
    total_mlm_loss = 0.0

    total_att_f_loss = 0.0
    total_att_b_loss = 0.0
    total_att_m_loss = 0.0
    total_att_l_loss = 0.0

    total_kd_loss = 0.0
    total_e_loss = 0.0

    total_lin_f_loss = 0.0
    total_lin_b_loss = 0.0
    total_lin_m_loss = 0.0
    total_lin_l_loss = 0.0

    total_teacher_loss = 0.0
    total_grad_norm = 0.0

    optimizer.zero_grad()

    for idx, batch in tqdm(enumerate(train_dataloader), desc=f"Training epoch {epoch}", unit=f"Batch", total=len(train_dataloader)):
        for k, v in batch.items():
            batch[k] = v.to(device)

        student_outputs = student_model(**batch)
        teacher_outputs = teacher_model(**batch)

        student_hooks = student_model.outputs_dict
        teacher_hooks = teacher_model.outputs_dict

        student_logits = student_outputs[1]
        teacher_logits = teacher_outputs[1]


        # Loss calculation
        T = 4
        B, L, V = student_logits.shape
        teacher_probs = F.softmax(teacher_logits / T, dim = -1)
        student_log_probs = F.log_softmax(student_logits / T, dim = -1)

        kd_loss = F.kl_div(student_log_probs.view(-1, V), teacher_probs.view(-1, V), reduction = 'sum') * T * T
        kd_loss = kd_loss / (B * L)

        att_f_loss, att_b_loss, att_m_loss, att_l_loss, e_loss, lin_loss_f, lin_loss_b, lin_loss_m, lin_loss_l = loss_fn(student_hooks, teacher_hooks)
        mlm_loss = student_outputs[0] 
        teacher_mlm_loss = teacher_outputs[0].item()

        # print('\n\n')
        # print(f"attf <---> {att_f_loss}")
        # print(f"attb <---> {att_b_loss}")
        # print(f"attm <---> {att_m_loss}")
        # print(f"attl <---> {att_l_loss}")

        # print(f"kd <---> {kd_loss}")
        # print(f"e <---> {e_loss}")

        # print(f"linf <---> {lin_loss_f}")
        # print(f"linb <---> {lin_loss_b}")
        # print(f"linm <---> {lin_loss_m}")
        # print(f"linl <---> {lin_loss_l}")

        # print(f"mlm <---> {mlm_loss}") 
        # print(f"teacher_mlm <---> {teacher_mlm_loss}")
        # print('\n\n')

        loss = att_f_loss + att_m_loss + att_b_loss + att_l_loss + kd_loss + e_loss + lin_loss_f + lin_loss_b + lin_loss_m + lin_loss_l + mlm_loss

        loss = loss / accumulation_steps

        loss.backward()
        # print('\n\n')
        # print(f"student grad norm -- {get_grad_norm(student_model)}")
        # print(f"teacher grad norm -- {get_grad_norm(teacher_model)}")
        # print('\n\n')

        # Adding losses to total loss count
        total_att_f_loss += att_f_loss.item()
        total_att_b_loss += att_b_loss.item()
        total_att_m_loss += att_m_loss.item()
        total_att_l_loss += att_l_loss.item()

        total_kd_loss += kd_loss.item()
        total_e_loss += e_loss.item()

        total_lin_f_loss += lin_loss_f.item()
        total_lin_b_loss += lin_loss_b.item()
        total_lin_m_loss += lin_loss_m.item()
        total_lin_l_loss += lin_loss_l.item()

        total_mlm_loss += mlm_loss.item()      
        total_teacher_loss += teacher_mlm_loss
        total_grad_norm += get_grad_norm(student_model)
        total_loss += loss.item() * accumulation_steps

        # Memory management
        student_model.outputs_dict.clear()
        teacher_model.outputs_dict.clear()
        torch.cuda.empty_cache()
        
        # Log to wandb on each log steps, just on main process
        if is_main_process():
            
            if (idx + 1) % log_steps == 0:
                
                # Taking average for the last log_steps
                avg_loss = total_loss / log_steps
                avg_mlm_loss = total_mlm_loss / log_steps

                avg_att_f_loss = total_att_f_loss / log_steps
                avg_att_b_loss = total_att_b_loss / log_steps
                avg_att_m_loss = total_att_m_loss / log_steps
                avg_att_l_loss = total_att_l_loss / log_steps

                avg_kd_loss = total_kd_loss / log_steps
                avg_e_loss = total_e_loss / log_steps

                avg_lin_f_loss = total_lin_f_loss / log_steps
                avg_lin_b_loss = total_lin_b_loss / log_steps
                avg_lin_m_loss = total_lin_m_loss / log_steps
                avg_lin_l_loss = total_lin_l_loss / log_steps

                avg_teacher_mlm_loss = total_teacher_loss / log_steps

                # Reset total losses
                total_att_f_loss = 0.0
                total_att_b_loss = 0.0
                total_att_m_loss = 0.0
                total_att_l_loss = 0.0

                total_kd_loss = 0.0
                total_e_loss = 0.0

                total_lin_f_loss = 0.0
                total_lin_b_loss = 0.0
                total_lin_m_loss = 0.0
                total_lin_l_loss = 0.0

                total_mlm_loss = 0.0
                total_teacher_loss = 0.0
                total_loss = 0.0

                current_lr = scheduler.get_last_lr()[0]
                avg_grad_norm = total_grad_norm / log_steps
                total_grad_norm = 0.0

                log_to_wandb_train_pretrain(avg_loss,avg_mlm_loss, avg_att_f_loss, avg_att_b_loss, avg_att_m_loss, avg_att_l_loss, avg_kd_loss, avg_e_loss, avg_lin_f_loss, avg_lin_b_loss, avg_lin_m_loss, avg_lin_l_loss, avg_teacher_mlm_loss, current_lr, avg_grad_norm)

            if (idx + 1) % eval_steps == 0:
                eval_pretrain(student_model, teacher_model, val_dataloader, loss_fn, device)

        # Optimizer and scheduler steps
        if (idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        

    if (idx + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

    student_model.outputs_dict.clear()
    teacher_model.outputs_dict.clear()
    torch.cuda.empty_cache()
    if epoch == total_epochs - 1:
        save_models(student_model=student_model, teacher_model=teacher_model, epoch='final', config=config, logger=logger)
        dist.barrier()


    return 


def eval_pretrain(student_model: nn.Module, teacher_model: nn.Module, val_dataloader: DataLoader, loss_fn: Callable, device: str) -> None:

    total_loss = 0.0
    total_mlm_loss = 0.0

    total_att_f_loss = 0.0
    total_att_b_loss = 0.0
    total_att_m_loss = 0.0
    total_att_l_loss = 0.0

    total_kd_loss = 0.0
    total_e_loss = 0.0

    total_lin_f_loss = 0.0
    total_lin_b_loss = 0.0
    total_lin_m_loss = 0.0
    total_lin_l_loss = 0.0

    total_teacher_loss = 0.0

    with torch.no_grad():

        for idx, batch in tqdm(enumerate(val_dataloader), desc=f"Eval", unit=f"Batch", total=len(val_dataloader)):
            for k, v in batch.items():
                batch[k] = v.to(device)

            student_outputs = student_model(**batch)
            teacher_outputs = teacher_model(**batch)

            student_hooks = student_model.outputs_dict
            teacher_hooks = teacher_model.outputs_dict

            student_logits = student_outputs[1]
            teacher_logits = teacher_outputs[1]

            T = 5
            B, L, V = student_logits.shape
            teacher_probs = F.softmax(teacher_logits / T, dim = -1)
            student_log_probs = F.log_softmax(student_logits / T, dim = -1)

            kd_loss = F.kl_div(student_log_probs.view(-1, V), teacher_probs.view(-1, V), reduction = 'sum') * T * T
            kd_loss = kd_loss / (B * L)

            att_f_loss, att_b_loss, att_m_loss, att_l_loss, e_loss, lin_loss_f, lin_loss_b, lin_loss_m, lin_loss_l = loss_fn(student_hooks, teacher_hooks)
            mlm_loss = student_outputs[0]
            teacher_mlm_loss = teacher_outputs[0].item()

            student_model.outputs_dict.clear()
            teacher_model.outputs_dict.clear()
            torch.cuda.empty_cache()

            # Adding losses to total loss count
            total_att_f_loss += att_f_loss.item()
            total_att_b_loss += att_b_loss.item()
            total_att_m_loss += att_m_loss.item()
            total_att_l_loss += att_l_loss.item()

            total_kd_loss += kd_loss.item()
            total_e_loss += e_loss.item()

            total_lin_f_loss += lin_loss_f.item()
            total_lin_b_loss += lin_loss_b.item()
            total_lin_m_loss += lin_loss_m.item()
            total_lin_l_loss += lin_loss_l.item()

            total_mlm_loss += mlm_loss.item()
            total_teacher_loss += teacher_mlm_loss
            loss = att_f_loss + att_m_loss + att_b_loss + att_l_loss + kd_loss + e_loss + lin_loss_f + lin_loss_b + lin_loss_m + lin_loss_l + mlm_loss
            total_loss += loss.item()

            
        # Taking average for the last log_steps
        log_steps = len(val_dataloader)
        avg_loss = total_loss / log_steps
        avg_mlm_loss = total_mlm_loss / log_steps

        avg_att_f_loss = total_att_f_loss / log_steps
        avg_att_b_loss = total_att_b_loss / log_steps
        avg_att_m_loss = total_att_m_loss / log_steps
        avg_att_l_loss = total_att_l_loss / log_steps

        avg_kd_loss = total_kd_loss / log_steps
        avg_e_loss = total_e_loss / log_steps

        avg_lin_f_loss = total_lin_f_loss / log_steps
        avg_lin_b_loss = total_lin_b_loss / log_steps
        avg_lin_m_loss = total_lin_m_loss / log_steps
        avg_lin_l_loss = total_lin_l_loss / log_steps

        avg_teacher_mlm_loss = total_teacher_loss / log_steps

        student_model.outputs_dict.clear()
        teacher_model.outputs_dict.clear()
        torch.cuda.empty_cache()
       
        log_to_wandb_eval_pretrain(avg_loss, avg_mlm_loss, avg_att_f_loss, avg_att_b_loss, avg_att_m_loss, avg_att_l_loss, avg_kd_loss, avg_e_loss, avg_lin_f_loss, avg_lin_b_loss, avg_lin_m_loss, avg_lin_l_loss, avg_teacher_mlm_loss)
        logger.info("Eval done")

        return 


def apply_noise(seq_ids_batch: torch.Tensor, noise_prob: float) -> torch.Tensor:
    new_seq = seq_ids_batch.clone()
    B, L = new_seq.shape
    idx = torch.arange(L, device=new_seq.device)
    eligible_idx = (idx > 0) & (idx < L - 1) # shape (L,)   true for all indices except first and last

    eligible_idx = eligible_idx.unsqueeze(0).expand(B, L) # (L,) -> (1,L) -> (B, L)
    not_noise = new_seq != 4106      # true for all tokens that arent already N 
    not_mask = new_seq != 2         # true for all tokens that arent [MASK]
    
    is_mask = new_seq == 2

    mask = not_noise & eligible_idx & not_mask
    random_tensor = torch.rand(new_seq.shape, device=new_seq.device)
    noise_mask = random_tensor < noise_prob     # mask for tokens that are becoming N
    final_mask = mask & noise_mask

    new_seq[final_mask] = 4106

    return new_seq


def pretrain_epoch_with_noise(student_model: nn.Module, teacher_model: nn.Module, train_dataloader: DataLoader, val_dataloader: DataLoader, optimizer: Optimizer, scheduler,
                 loss_fn: Callable, device: str, epoch:int, save_dir:str = None, loss_weights = None, accumulation_steps: int = None, eval_steps: int = None,
                 log_steps: int = None, total_epochs: int = None, config = None) -> None:
    train_dataloader.sampler.set_epoch(epoch)

    total_loss = 0.0
    total_mlm_loss = 0.0

    total_att_f_loss = 0.0
    total_att_b_loss = 0.0
    total_att_m_loss = 0.0
    total_att_l_loss = 0.0

    total_kd_loss = 0.0
    total_e_loss = 0.0

    total_lin_f_loss = 0.0
    total_lin_b_loss = 0.0
    total_lin_m_loss = 0.0
    total_lin_l_loss = 0.0

    total_teacher_loss = 0.0
    total_grad_norm = 0.0

    optimizer.zero_grad()

    noise_prob = 0.08 if epoch < 2 else 0.12

    for idx, batch in tqdm(enumerate(train_dataloader), desc=f"Training epoch {epoch+1}/{total_epochs}", unit=f"Batch", total=len(train_dataloader)):
        batch_student = {}
        batch_teacher = {}
        
        for k, v in batch.items():
            batch_teacher[k] = v.to(device)
            if k == "input_ids":
                batch_student[k] = apply_noise(v,noise_prob=noise_prob).to(device)
            else:
                batch_student[k] = v.to(device)

        student_outputs = student_model(**batch_student)
        teacher_outputs = teacher_model(**batch_teacher)

        student_hooks = student_model.outputs_dict
        teacher_hooks = teacher_model.outputs_dict

        student_logits = student_outputs[1]
        teacher_logits = teacher_outputs[1]


        # Loss calculation
        T = 4
        B, L, V = student_logits.shape
        teacher_probs = F.softmax(teacher_logits / T, dim = -1)
        student_log_probs = F.log_softmax(student_logits / T, dim = -1)

        kd_loss = F.kl_div(student_log_probs.view(-1, V), teacher_probs.view(-1, V), reduction = 'sum') * T * T
        kd_loss = kd_loss * 4 / (B * L)

        att_f_loss, att_b_loss, att_m_loss, att_l_loss, e_loss, lin_loss_f, lin_loss_b, lin_loss_m, lin_loss_l = loss_fn(student_hooks, teacher_hooks)
        mlm_loss = student_outputs[0] 
        teacher_mlm_loss = teacher_outputs[0].item()

        # print('\n\n')
        # print(f"attf <---> {att_f_loss}")
        # print(f"attb <---> {att_b_loss}")
        # print(f"attm <---> {att_m_loss}")
        # print(f"attl <---> {att_l_loss}")

        # print(f"kd <---> {kd_loss}")
        # print(f"e <---> {e_loss}")

        # print(f"linf <---> {lin_loss_f}")
        # print(f"linb <---> {lin_loss_b}")
        # print(f"linm <---> {lin_loss_m}")
        # print(f"linl <---> {lin_loss_l}")

        # print(f"mlm <---> {mlm_loss}") 
        # print(f"teacher_mlm <---> {teacher_mlm_loss}")
        # print('\n\n')

        loss = att_f_loss + att_m_loss + att_b_loss + att_l_loss + kd_loss + e_loss + lin_loss_f + lin_loss_b + lin_loss_m + lin_loss_l + mlm_loss

        loss = loss / accumulation_steps

        loss.backward()
        # print('\n\n')
        # print(f"student grad norm -- {get_grad_norm(student_model)}")
        # print(f"teacher grad norm -- {get_grad_norm(teacher_model)}")
        # print('\n\n')

        # Adding losses to total loss count
        total_att_f_loss += att_f_loss.item()
        total_att_b_loss += att_b_loss.item()
        total_att_m_loss += att_m_loss.item()
        total_att_l_loss += att_l_loss.item()

        total_kd_loss += kd_loss.item()
        total_e_loss += e_loss.item()

        total_lin_f_loss += lin_loss_f.item()
        total_lin_b_loss += lin_loss_b.item()
        total_lin_m_loss += lin_loss_m.item()
        total_lin_l_loss += lin_loss_l.item()

        total_mlm_loss += mlm_loss.item()     
        total_teacher_loss += teacher_mlm_loss
        total_grad_norm += get_grad_norm(student_model)
        total_loss += loss.item() * accumulation_steps

        # Memory management
        student_model.outputs_dict.clear()
        teacher_model.outputs_dict.clear()
        torch.cuda.empty_cache()
        
        # Log to wandb on each log steps, just on main process
        if is_main_process():
            
            if (idx + 1) % log_steps == 0:
                
                # Taking average for the last log_steps
                avg_loss = total_loss / log_steps
                avg_mlm_loss = total_mlm_loss / log_steps

                avg_att_f_loss = total_att_f_loss / log_steps
                avg_att_b_loss = total_att_b_loss / log_steps
                avg_att_m_loss = total_att_m_loss / log_steps
                avg_att_l_loss = total_att_l_loss / log_steps

                avg_kd_loss = total_kd_loss / log_steps
                avg_e_loss = total_e_loss / log_steps

                avg_lin_f_loss = total_lin_f_loss / log_steps
                avg_lin_b_loss = total_lin_b_loss / log_steps
                avg_lin_m_loss = total_lin_m_loss / log_steps
                avg_lin_l_loss = total_lin_l_loss / log_steps

                avg_teacher_mlm_loss = total_teacher_loss / log_steps

                # Reset total losses
                total_att_f_loss = 0.0
                total_att_b_loss = 0.0
                total_att_m_loss = 0.0
                total_att_l_loss = 0.0

                total_kd_loss = 0.0
                total_e_loss = 0.0

                total_lin_f_loss = 0.0
                total_lin_b_loss = 0.0
                total_lin_m_loss = 0.0
                total_lin_l_loss = 0.0

                total_mlm_loss = 0.0
                total_teacher_loss = 0.0
                total_loss = 0.0

                current_lr = scheduler.get_last_lr()[0]
                avg_grad_norm = total_grad_norm / log_steps
                total_grad_norm = 0.0

                log_to_wandb_train_pretrain(avg_loss,avg_mlm_loss, avg_att_f_loss, avg_att_b_loss, avg_att_m_loss, avg_att_l_loss, avg_kd_loss, avg_e_loss, avg_lin_f_loss, avg_lin_b_loss, avg_lin_m_loss, avg_lin_l_loss, avg_teacher_mlm_loss, current_lr, avg_grad_norm)

            if (idx + 1) % eval_steps == 0:
                eval_pretrain(student_model, teacher_model, val_dataloader, loss_fn, device)

        # Optimizer and scheduler steps
        if (idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        

    if (idx + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

    student_model.outputs_dict.clear()
    teacher_model.outputs_dict.clear()
    torch.cuda.empty_cache()
    if epoch == total_epochs - 1:
        save_models(student_model=student_model, teacher_model=teacher_model, epoch='final', config=config, logger=logger)
        dist.barrier()
    

    return 

def log_to_wandb_train_pretrain_ppo(avg_mlm_loss, avg_kd_loss, avg_mse_loss, avg_total_loss, avg_grad_norm,avg_grad_norm_ppo,current_lr,experts_choices,teacher_choices):
    # experts_choices = experts_choices.astype(int)
    # teacher_choices = teacher_choices.astype(int)
    # hist_values_teacher = np.repeat(np.arange(4), teacher_choices)
    # hist_values_experts = np.repeat(np.arange(5), experts_choices)
    log = {
        'train/avg_mlm_loss': avg_mlm_loss, 
        'train/avg_kd_loss': avg_kd_loss,
        'train/avg_mse_loss': avg_mse_loss,
        'train/avg_total_loss': avg_total_loss,
        'train/avg_grad_norm': avg_grad_norm,
        'train/avg_grad_norm_ppo': avg_grad_norm_ppo,
        'train/current_lr': current_lr,
        # "train/teacher_usage": wandb.Histogram(
        #     np.repeat(np.arange(4), teacher_choices)
        # ),
        # "train/experts_usage": wandb.Histogram(
        #     np.repeat(np.arange(5), experts_choices)
        # ),
    }
    wandb.log(log)
    return

def eval_mlm_ppo(model, dataloader, device):
    local_mlm_loss = None
    local_num_samples = torch.tensor(0).to(device)
    model.eval()

    with torch.no_grad():
    
        for idx, batch in tqdm(enumerate(dataloader), desc=f"validation", unit=f"Batch", total=len(dataloader)):
            for k, v in batch.items():
                batch[k] = v.to(device)

            student_mlm_loss, _, _ = model(batch['input_ids_student'], batch['labels_student'])

            if local_mlm_loss is None:
                local_mlm_loss = student_mlm_loss
            else:
                local_mlm_loss += student_mlm_loss


            local_num_samples += 1 #batch['input_ids'].size(0)
        dist.all_reduce(local_mlm_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_num_samples, op=dist.ReduceOp.SUM)
        total_mlm_loss = local_mlm_loss.item() / local_num_samples.item()
        if is_main_process():
            wandb.log({'eval/mlm_loss': total_mlm_loss})
            ic(f"Eval MLM loss: {total_mlm_loss}")
        model.train()
    return

def pretrain_epoch_ppo(student_model: nn.Module, teacher_model: nn.Module, ppo_chooser: nn.Module, ppo_optimizer, train_dataloader: DataLoader, val_dataloader: DataLoader, optimizer: Optimizer, scheduler,
                 loss_fn: Callable, device: str, epoch:int, save_dir:str = None, loss_weights = None, accumulation_steps: int = None, eval_steps: int = None,
                 log_steps: int = None, total_epochs:int = None, config = None):

    total_mlm_loss = 0.0
    total_grad_norm = 0.0
    total_ppo_grad_norm = 0.0
    total_kd_loss = 0.0
    total_mse_loss = 0.0


    train_dataloader.sampler.set_epoch(epoch)
    optimizer.zero_grad()
    ppo_optimizer.zero_grad()

    teacher_choices = None
    experts_choices = None

    for idx, batch in tqdm(enumerate(train_dataloader), desc=f"Training epoch {epoch}", unit=f"Batch", total=len(train_dataloader)):
        for k, v in batch.items():
            batch[k] = v.to(device)

        student_mlm_loss, student_logits, student_hidden_states  = student_model(batch['input_ids'], batch['labels'])
        #ic(expert_distr)
        teacher_idx, critic_values, distr = ppo_chooser(student_hidden_states.detach())
        # ic(teacher_idx)
        # ic(critic_values)
        with torch.no_grad():
            teacher_logits, teacher_hidden_states = teacher_model(batch['input_ids'], teacher_idx)
            teacher_logits = teacher_logits.detach()
        

        # Loss calculation
        T = config.train.loss_T
        B, L, V = student_logits.shape
        teacher_probs = F.softmax(teacher_logits / T, dim = -1) + 1e-8
        student_log_probs = F.log_softmax(student_logits / T, dim = -1)
        kd_loss = F.kl_div(student_log_probs.view(-1, V), teacher_probs.view(-1, V), reduction = 'batchmean') * T * T
        kd_loss = kd_loss 
        #ic(kd_loss)

        # mse_loss_fn = nn.MSELoss()
        # mse_loss = mse_loss_fn(student_hidden_states, teacher_hidden_states)

        loss = student_mlm_loss + kd_loss 
        # ic(mse_loss)
        # ic(student_mlm_loss)
        # ic(kd_loss)
        # ic(uniform_loss)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=200.0)
        torch.nn.utils.clip_grad_norm_(teacher_model.parameters(), max_norm=200.0)
        # ic(get_grad_norm(student_model))
        # ic(get_grad_norm(teacher_model))

        total_grad_norm += get_grad_norm(student_model)
        total_mlm_loss += student_mlm_loss.item()
        #total_mse_loss += mse_loss.item()
        total_kd_loss += kd_loss.item()
        total_loss = total_mlm_loss + total_mse_loss + total_kd_loss

        # PPO 
        reward = -student_mlm_loss.detach() # (1,)
        advantage = reward - critic_values # (1,) - (batch_size,)  -> (batch_size,)
        #ic(advantage)
        #advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8) # normalize
        #ic(advantage)
        log_probs = distr.log_prob(teacher_idx) # (batch_size,)  ---> these are log probs of teachers that were chosen, we want to max this
        
        for _ in range(config.train.ppo_epochs): 
            # get new policy & value
            _, new_values, new_distr = ppo_chooser(student_hidden_states.detach())

            new_log_probs = new_distr.log_prob(teacher_idx)
            ratio = (new_log_probs - log_probs.detach()).exp() # if this is >1 

            surr1 = ratio * advantage.detach() 
            surr2 = torch.clamp(ratio, 1 - config.train.ppo_clip, 1 + config.train.ppo_clip) * advantage.detach() 
            policy_loss = -torch.min(surr1, surr2).mean()
            reward_vec = reward.expand_as(new_values)
            value_loss  = F.mse_loss(new_values, reward_vec)

            (policy_loss + 0.5 * value_loss).backward()
            #ic(policy_loss + 0.5 * value_loss)
            torch.nn.utils.clip_grad_norm_(ppo_chooser.parameters(), max_norm=10.0)
            #ic(get_grad_norm(ppo_chooser))
            total_ppo_grad_norm += get_grad_norm(ppo_chooser)
            ppo_optimizer.step()
            ppo_optimizer.zero_grad()
            
        del student_hidden_states, student_logits, teacher_hidden_states, teacher_logits
        torch.cuda.empty_cache()
        # update teacher and expert counts


         # Log to wandb on each log steps, just on main process
        if is_main_process():
            
            if (idx + 1) % (log_steps * accumulation_steps) == 0:
               
                current_lr = scheduler.get_last_lr()[0]
                avg_grad_norm = total_grad_norm / (log_steps * accumulation_steps)
                avg_grad_norm_ppo = total_ppo_grad_norm / (log_steps * config.train.ppo_epochs)
                avg_mse_loss = total_mse_loss / (log_steps * accumulation_steps)
                avg_mlm_loss = total_mlm_loss / (log_steps * accumulation_steps)
                avg_kd_loss = total_kd_loss / (log_steps * accumulation_steps)
                avg_total_loss = total_loss / (log_steps * accumulation_steps)

                log_to_wandb_train_pretrain_ppo(avg_mlm_loss=avg_mlm_loss, avg_kd_loss=avg_kd_loss, avg_mse_loss=avg_mse_loss, avg_total_loss=avg_total_loss, avg_grad_norm=avg_grad_norm,avg_grad_norm_ppo=avg_grad_norm_ppo,current_lr=current_lr, experts_choices=experts_choices, teacher_choices=teacher_choices)

                ic(avg_mlm_loss)
                ic(avg_grad_norm)
                ic(avg_kd_loss)
                ic(avg_grad_norm_ppo)

                total_ppo_grad_norm = 0.0
                total_grad_norm = 0.0
                total_mlm_loss = 0.0
                total_loss = 0.0
                total_kd_loss = 0.0
                total_mse_loss = 0.0

                teacher_choices = None
                experts_choices = None
        dist.barrier()

        if (idx + 1) % (eval_steps * accumulation_steps) == 0:
            eval_mlm_ppo(student_model, val_dataloader, device)

        # Optimizer and scheduler steps
        if (idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

    if (idx + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

        ppo_optimizer.step()
        ppo_optimizer.zero_grad()

    torch.cuda.empty_cache()

    return 


def pretrain_epoch_normal(student_model: nn.Module, teacher_model: nn.Module, ppo_chooser: nn.Module, ppo_optimizer, train_dataloader: DataLoader, val_dataloader: DataLoader, optimizer: Optimizer, scheduler,
                 loss_fn: Callable, device: str, epoch:int, save_dir:str = None, loss_weights = None, accumulation_steps: int = None, eval_steps: int = None,
                 log_steps: int = None, total_epochs:int = None, config = None):

    total_mlm_loss = 0.0
    total_grad_norm = 0.0


    train_dataloader.sampler.set_epoch(epoch)
    optimizer.zero_grad()

    teacher_choices = None
    experts_choices = None

    for idx, batch in tqdm(enumerate(train_dataloader), desc=f"Training epoch {epoch}", unit=f"Batch", total=len(train_dataloader)):
        for k, v in batch.items():
            batch[k] = v.to(device)

        student_mlm_loss, student_logits, student_hidden_states = student_model(batch['input_ids'], batch['labels'])
        
        loss = student_mlm_loss
        #ic(loss)
        #ic(balance_loss)

        
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=100.0)
        # torch.nn.utils.clip_grad_norm_(teacher_model.parameters(), max_norm=100.0)
        # ic(get_grad_norm(student_model))
        # ic(get_grad_norm(teacher_model))

        total_grad_norm += get_grad_norm(student_model)
        total_mlm_loss += student_mlm_loss.item()
        total_loss = total_mlm_loss 

        
         # Log to wandb on each log steps, just on main process
        if is_main_process():
            
            if (idx + 1) % (log_steps * accumulation_steps) == 0:
               
                current_lr = scheduler.get_last_lr()[0]
                avg_grad_norm = total_grad_norm / (log_steps * accumulation_steps)
                avg_mlm_loss = total_mlm_loss / (log_steps * accumulation_steps)
                avg_total_loss = total_loss / (log_steps * accumulation_steps)
                total_grad_norm = 0.0

                log_to_wandb_train_pretrain_ppo(avg_mlm_loss=avg_mlm_loss, avg_kd_loss=0.0, avg_mse_loss=0.0, avg_total_loss=avg_total_loss, avg_grad_norm=avg_grad_norm,avg_grad_norm_ppo=0.0,current_lr=current_lr, experts_choices=experts_choices, teacher_choices=teacher_choices)
                ic(avg_mlm_loss)
                ic(avg_grad_norm)

                total_grad_norm = 0.0
                total_mlm_loss = 0.0
                total_loss = 0.0

        dist.barrier()

        if (idx + 1) % (eval_steps * accumulation_steps) == 0:
            eval_mlm_ppo(student_model, val_dataloader, device)

        # Optimizer and scheduler steps
        if (idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

    if (idx + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()


    torch.cuda.empty_cache()

    return 


def pretrain_epoch_kd(student_model: nn.Module, teacher_model: nn.Module, ppo_chooser: nn.Module, ppo_optimizer, train_dataloader: DataLoader, val_dataloader: DataLoader, optimizer: Optimizer, scheduler,
                 loss_fn: Callable, device: str, epoch:int, save_dir:str = None, loss_weights = None, accumulation_steps: int = None, eval_steps: int = None,
                 log_steps: int = None, total_epochs:int = None, config = None):

    total_mlm_loss = 0.0
    total_grad_norm = 0.0
    total_kd_loss = 0.0
    total_mse_loss = 0.0


    train_dataloader.sampler.set_epoch(epoch)
    optimizer.zero_grad()

    teacher_choices = None
    experts_choices = None
    minus_T = 0 if epoch < 15 else 1 if epoch < 25 else 2
    T = config.train.loss_T - minus_T
    print(10 * '*************\n')

    for idx, batch in tqdm(enumerate(train_dataloader), desc=f"Training epoch {epoch}", unit=f"Batch", total=len(train_dataloader)):
        for k, v in batch.items():
            batch[k] = v.to(device)

        student_mlm_loss, student_logits, student_hidden_states = student_model(batch['input_ids_student'], batch['labels_student'])

        with torch.no_grad():
            teacher_logits, teacher_mean_emb = teacher_model(batch['input_ids_teacher'])
            teacher_logits = teacher_logits.detach()

        student_mean_emb = train_dataloader.dataset.tokenizer_student.get_cls_mean_emb(student_hidden_states, batch['input_ids_student'])
        student_logits = train_dataloader.dataset.tokenizer_student.get_non_cls_logits(student_logits, batch['input_ids_student'])
        teacher_logits = train_dataloader.dataset.tokenizer_student.get_non_cls_logits(teacher_logits, batch['input_ids_teacher'])

        local_ok = torch.tensor(int(student_logits.shape == teacher_logits.shape and student_mean_emb.shape == teacher_mean_emb.shape), device=student_logits.device)
        dist.all_reduce(local_ok, op=dist.ReduceOp.MIN)
        global_ok = bool(local_ok.item())
        if not global_ok:
            # if is_main_process():
            #     print("Shape mismatch between student and teacher logits or mean embeddings. Skipping this batch.")
            continue


        # KD Loss calculation
        B, L, V = student_logits.shape
        teacher_probs = F.softmax(teacher_logits / T, dim = -1) + 1e-8
        student_log_probs = F.log_softmax(student_logits / T, dim = -1)
        kd_loss = F.kl_div(student_log_probs.view(-1, V), teacher_probs.view(-1, V), reduction = 'batchmean') * T * T
        #ic(kd_loss)

        # Mean emb loss calculation
        cls_mse = F.mse_loss(student_mean_emb, teacher_mean_emb) / 600 
        cls_cos = (1 - F.cosine_similarity(student_mean_emb, teacher_mean_emb, dim=-1)) / 2
        cls_emb_loss = cls_mse + cls_cos
        #ic(cls_emb_loss)
        




        loss = student_mlm_loss + kd_loss + cls_emb_loss
        #ic(student_mlm_loss)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=200.0)
        # ic(get_grad_norm(student_model))
        # ic(get_grad_norm(teacher_model))

        total_grad_norm += get_grad_norm(student_model)
        total_mlm_loss += student_mlm_loss.item()
        total_kd_loss += kd_loss.item()
        total_mse_loss += cls_emb_loss.item()
        total_loss = total_mlm_loss + total_mse_loss + total_kd_loss

        
        del student_hidden_states, student_logits, teacher_mean_emb, teacher_logits
        torch.cuda.empty_cache()

         # Log to wandb on each log steps, just on main process
        if is_main_process():
            
            if (idx + 1) % (log_steps * accumulation_steps) == 0:
               
                current_lr = scheduler.get_last_lr()[0]
                avg_grad_norm = total_grad_norm / (log_steps * accumulation_steps)
                avg_mse_loss = total_mse_loss / (log_steps * accumulation_steps)
                avg_mlm_loss = total_mlm_loss / (log_steps * accumulation_steps)
                avg_kd_loss = total_kd_loss / (log_steps * accumulation_steps)
                avg_total_loss = total_loss / (log_steps * accumulation_steps)
                total_grad_norm = 0.0

                log_to_wandb_train_pretrain_ppo(avg_mlm_loss=avg_mlm_loss, avg_kd_loss=avg_kd_loss, avg_mse_loss=avg_mse_loss, avg_total_loss=avg_total_loss, avg_grad_norm=avg_grad_norm,avg_grad_norm_ppo=0.0,current_lr=current_lr, experts_choices=experts_choices, teacher_choices=teacher_choices)
                # ic(avg_mlm_loss)
                # ic(avg_grad_norm)
                # ic(avg_kd_loss)
                print(f"Avg mlm loss: {avg_mlm_loss}")
                print(f"Avg grad norm: {avg_grad_norm}")
                print(f"Avg kd loss: {avg_kd_loss}")
                print(f"Avg mse loss {avg_mse_loss}")

                total_mlm_loss = 0.0
                total_loss = 0.0
                total_kd_loss = 0.0
                total_mse_loss = 0.0

                teacher_choices = None
                experts_choices = None
        dist.barrier()

        if (idx + 1) % (eval_steps * accumulation_steps) == 0:
            eval_mlm_ppo(student_model, val_dataloader, device)

        # Optimizer and scheduler steps
        if (idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

    if (idx + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()


    torch.cuda.empty_cache()
    train_dataloader.dataset.increase_epoch()
    val_dataloader.dataset.increase_epoch()

    return 


def pretrain_epoch_kd2(student_model: nn.Module, teacher_model: nn.Module, train_dataloader: DataLoader, val_dataloader: DataLoader, optimizer: Optimizer, scheduler,
                 loss_fn: Callable, device: str, epoch:int, save_dir:str = None, loss_weights = None, accumulation_steps: int = None, eval_steps: int = None,
                 log_steps: int = None, total_epochs:int = None, config = None):

    total_mlm_loss = 0.0
    total_grad_norm = 0.0
    total_kd_loss = 0.0
    total_mse_loss = 0.0


    train_dataloader.sampler.set_epoch(epoch)
    optimizer.zero_grad()

    minus_T = 0 if epoch < 17 else 1 if epoch < 34 else 2 if epoch < 45 else 3
    T = config.train.loss_T - minus_T

    M = 100 if epoch < 3 else 70 if epoch < 7 else 50 if epoch < 12 else 30 if epoch < 15 else 20 if epoch < 20 else 10 if epoch <25 else 5 if epoch < 30 else 2 if epoch < 35 else 1

    for idx, batch in tqdm(enumerate(train_dataloader), desc=f"Training epoch {epoch}", unit=f"Batch", total=len(train_dataloader)):
        for k, v in batch.items():
            batch[k] = v.to(device)

        student_mlm_loss, student_logits, student_hidden_states = student_model(batch['input_ids_student'], batch['labels_student'])

        with torch.no_grad():
            teacher_logits, teacher_hidden_states = teacher_model(batch['input_ids_teacher'])
            teacher_logits = teacher_logits.detach()
            teacher_hidden_states = teacher_hidden_states.detach()


        # KD Loss calculation
        B, L, V = student_logits.shape
        teacher_probs = F.softmax(teacher_logits / T, dim = -1) + 1e-8
        student_log_probs = F.log_softmax(student_logits / T, dim = -1)
        kd_loss = F.kl_div(student_log_probs.view(-1, V), teacher_probs.view(-1, V), reduction = 'batchmean') * T * T
        #ic(kd_loss)

        # MSE Loss calculation
        mse_loss = F.mse_loss(student_hidden_states, teacher_hidden_states) / M
        #ic(mse_loss)
        

        loss = student_mlm_loss + kd_loss + mse_loss
        #ic(student_mlm_loss)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=200.0)
        # ic(get_grad_norm(student_model))
        # ic(get_grad_norm(teacher_model))

        total_grad_norm += get_grad_norm(student_model)
        total_mlm_loss += student_mlm_loss.item()
        total_kd_loss += kd_loss.item()
        total_mse_loss += mse_loss.item()
        total_loss = total_mlm_loss + total_kd_loss 

        
        del student_hidden_states, student_logits, teacher_logits
        torch.cuda.empty_cache()

         # Log to wandb on each log steps, just on main process
        if is_main_process():
            
            if (idx + 1) % (log_steps * accumulation_steps) == 0:
               
                current_lr = scheduler.get_last_lr()[0]
                avg_grad_norm = total_grad_norm / (log_steps * accumulation_steps)
                avg_mlm_loss = total_mlm_loss / (log_steps * accumulation_steps)
                avg_kd_loss = total_kd_loss / (log_steps * accumulation_steps)
                avg_total_loss = total_loss / (log_steps * accumulation_steps)
                avg_mse_loss = total_mse_loss / (log_steps * accumulation_steps)
                total_grad_norm = 0.0

                ic(avg_mlm_loss)
                ic(avg_grad_norm)
                ic(avg_kd_loss)
                ic(avg_mse_loss)
                # print(f"Avg mlm loss: {avg_mlm_loss}")
                # print(f"Avg grad norm: {avg_grad_norm}")
                # print(f"Avg kd loss: {avg_kd_loss}")

                total_mlm_loss = 0.0
                total_loss = 0.0
                total_kd_loss = 0.0
                total_mse_loss = 0.0

        dist.barrier()

        if (idx + 1) % (eval_steps * accumulation_steps) == 0:
            eval_mlm_ppo(student_model, val_dataloader, device)

        # Optimizer and scheduler steps
        if (idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

    if (idx + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()


    torch.cuda.empty_cache()
    train_dataloader.dataset.increase_epoch()
    val_dataloader.dataset.increase_epoch()

    return 

def update_ema(student: nn.Module, teacher: nn.Module, decay: float = 0.99):
    with torch.no_grad():
        for student_param, teacher_param in zip(student.parameters(), teacher.parameters()):
            teacher_param.data.mul_(decay).add_(student_param.data, alpha=1 - decay)


def self_distillation(student_model: nn.Module, teacher_model: nn.Module, train_dataloader: DataLoader, val_dataloader: DataLoader, optimizer: Optimizer, scheduler,
                device: str, epoch:int, config = None):
    
    total_mlm_loss_student = 0.0
    total_grad_norm_student = 0.0
    total_mlm_loss_teacher = 0.0
    total_grad_norm_teacher = 0.0
    total_kd_loss = 0.0
    total_kd_mse_loss = 0.0
    total_cls_sd_loss = 0.0

    train_dataloader.sampler.set_epoch(epoch)
    optimizer.zero_grad()
    log_steps = config.train.log_steps
    accumulation_steps = config.train.gradient_accumulation_steps
    eval_steps = config.train.eval_steps

    minus_T = 0 if epoch < 15 else 1 if epoch < 25 else 2
    T = config.train.loss_T - minus_T

    for idx, batch in tqdm(enumerate(train_dataloader), desc=f"Training epoch {epoch}", unit=f"Batch", total=len(train_dataloader)):
        for k, v in batch.items():
            batch[k] = v.to(device)

        _, student_logits, student_hidden_states = student_model(batch['input_ids_student'])
        teacher_mlm_loss, teacher_logits, teacher_hidden_states_mask = teacher_model(batch['input_ids_teacher'], batch['labels_teacher'])
        _, teacher_logits_no_mask, teacher_hidden_states = teacher_model(batch['input_ids_teacher_no_mask'])
        teacher_logits_no_mask = teacher_logits_no_mask.detach()
        teacher_hidden_states = teacher_hidden_states.detach()


        # Calculate cls sd loss
        student_cls_emb = train_dataloader.dataset.tokenizer_student.get_cls_logits(student_hidden_states, batch['input_ids_student']) # B, S, D
        teacher_cls_emb = train_dataloader.dataset.tokenizer_student.get_cls_logits(teacher_hidden_states, batch['input_ids_teacher_no_mask'])

        if student_cls_emb.size(1) > teacher_cls_emb.size(1):
            student_cls_emb = student_cls_emb[:, :teacher_cls_emb.size(1), :]
        elif student_cls_emb.size(1) < teacher_cls_emb.size(1):
            teacher_cls_emb = teacher_cls_emb[:, :student_cls_emb.size(1), :]

        mse = F.mse_loss(student_cls_emb, teacher_cls_emb) / 18
        cos = 1 - F.cosine_similarity(student_cls_emb, teacher_cls_emb, dim=-1).mean()
        # ic(mse)
        # ic(cos)
        # ic(student_mlm_loss)
        # ic(teacher_mlm_loss)
        cls_sd_loss = mse + cos
        first_loss = cls_sd_loss + teacher_mlm_loss


        teacher_logits = train_dataloader.dataset.tokenizer_student.get_non_cls_logits(teacher_logits, batch['input_ids_teacher'])
        teacher_logits_no_mask = train_dataloader.dataset.tokenizer_student.get_non_cls_logits(teacher_logits_no_mask, batch['input_ids_teacher_no_mask'])

        local_ok = torch.tensor(int(teacher_logits_no_mask.shape == teacher_logits.shape), device=teacher_logits.device)
        dist.all_reduce(local_ok, op=dist.ReduceOp.MIN)
        global_ok = bool(local_ok.item())
        if not global_ok:
            print("Not ok")
            continue


        # KD Loss calculation
        B, L, V = teacher_logits.shape
        teacher_probs_no_mask = F.softmax(teacher_logits_no_mask / T, dim = -1) + 1e-8
        teacher_log_probs = F.log_softmax(teacher_logits / T, dim = -1)
        kd_loss = F.kl_div(teacher_log_probs.view(-1, V), teacher_probs_no_mask.view(-1, V), reduction = 'batchmean') * T * T
        kd_mse_loss = F.mse_loss(teacher_hidden_states, teacher_hidden_states_mask)
        #ic(kd_loss)
        #ic(kd_mse_loss)



        loss = kd_loss + first_loss + kd_mse_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_model.parameters(), max_norm=200.0)
        torch.nn.utils.clip_grad_norm_(teacher_model.parameters(), max_norm=200.0)
        # ic(get_grad_norm(student_model))
        # ic(get_grad_norm(teacher_model))

        total_grad_norm_student += get_grad_norm(student_model)
        total_grad_norm_teacher += get_grad_norm(teacher_model)
        total_mlm_loss_student += 0
        total_mlm_loss_teacher += teacher_mlm_loss.item()
        total_cls_sd_loss += cls_sd_loss.item()
        total_kd_loss += kd_loss.item()
        total_kd_mse_loss += kd_mse_loss.item()
        
        del student_hidden_states, student_logits, teacher_hidden_states, teacher_logits, teacher_logits_no_mask, teacher_hidden_states_mask
        torch.cuda.empty_cache()

         # Log to wandb on each log steps, just on main process
        if is_main_process():
            
            if (idx + 1) % (log_steps * accumulation_steps) == 0:
               
                current_lr = scheduler.get_last_lr()[0]
                avg_grad_norm_student = total_grad_norm_student / (log_steps * accumulation_steps)
                avg_grad_norm_teacher = total_grad_norm_teacher / (log_steps * accumulation_steps)
                avg_mlm_loss_student = total_mlm_loss_student / (log_steps * accumulation_steps)
                avg_mlm_loss_teacher = total_mlm_loss_teacher / (log_steps * accumulation_steps)
                avg_kd_loss = total_kd_loss / (log_steps * accumulation_steps)
                avg_cls_sd_loss = total_cls_sd_loss / (log_steps * accumulation_steps)
                avg_kd_mse_loss = total_kd_mse_loss / (log_steps * accumulation_steps)

                ic(avg_mlm_loss_student)
                ic(avg_mlm_loss_teacher)
                ic(avg_grad_norm_student)
                ic(avg_grad_norm_teacher)
                ic(avg_kd_loss)
                ic(avg_kd_mse_loss)
                ic(avg_cls_sd_loss)

                total_mlm_loss_student = 0.0
                total_mlm_loss_teacher = 0.0
                total_grad_norm_student = 0.0
                total_grad_norm_teacher = 0.0
                total_kd_loss = 0.0
                total_kd_mse_loss = 0.0
                total_cls_sd_loss = 0.0
        if (idx + 1) % (eval_steps * accumulation_steps) == 0:
            eval_mlm_ppo(student_model, val_dataloader, device)
            eval_mlm_ppo(teacher_model, val_dataloader, device)

        # Optimizer and scheduler steps
        if (idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            update_ema(student_model, teacher_model, 0.9999)

    if (idx + 1) % accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()


    torch.cuda.empty_cache()
    train_dataloader.dataset.increase_epoch()
    val_dataloader.dataset.increase_epoch()

    return 


        

        


def compute_metrics_with_class(label, pred_prob, ignore_index=-100) -> dict:
    # Single label multi class classification
    predict = np.argmax(pred_prob, axis=-1)
    binary_classification = pred_prob.shape[-1] == 2
    label = label.reshape(-1)
    predict = predict.reshape(-1)
    mask = label != ignore_index
    label = label[mask]
    predict = predict[mask]

    if binary_classification:
        result = {
            'mcc_score': matthews_corrcoef(label, predict),
            'f1_score': f1_score(label, predict),
            'accuracy_score': accuracy_score(label, predict),
            'recall_score': recall_score(label, predict),
            'precision_score': precision_score(label, predict),
        }
    else:
        result = {
            'mcc_score': matthews_corrcoef(label, predict),
            'f1_score': f1_score(label, predict, average='macro'),
            'accuracy_score': accuracy_score(label, predict),
            'recall_score': recall_score(label, predict, average='macro'),
            'precision_score': precision_score(label, predict, average='macro'),
        }
    confu_matrix = confusion_matrix(label, predict)
    max_confu_matrix_size = 20
    if confu_matrix.shape[0] > max_confu_matrix_size:
        confu_matrix = confu_matrix[:max_confu_matrix_size, :max_confu_matrix_size]
        logger.info("Confusion matrix is too large, only show the first {}x{} part".format(
            max_confu_matrix_size, max_confu_matrix_size))
    cm_df = pd.DataFrame(confu_matrix, columns=[f'Pred_{i}' for i in range(confu_matrix.shape[1])],
                     index=[f'True_{i}' for i in range(confu_matrix.shape[0])])
    print(cm_df)
    cm_df.to_csv('confusion_matrix.csv', index=True)
    print("Saved confusion_matrix.csv")
    result["confu_matrix"] = str(confu_matrix)
    return result


        
