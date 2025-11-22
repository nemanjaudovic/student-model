import torch
import os
from transformers import PreTrainedModel, PreTrainedTokenizer
from torch.utils.data import DataLoader, Dataset
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from typing import Optional, Tuple


# def setup_model(model: PreTrainedModel) -> PreTrainedModel:

#     local_rank = os.environ["LOCAL_TANK"]
#     device = torch.device('cuda', local_rank)

#     model.to(device)
#     model = DDP(model, device_ids=[local_rank]) 

#     return model


def init_distibuted_mode(logger):
    torch.cuda.set_device(dist.get_rank())
    logger.info(f"Running on device{dist.get_rank()}/{dist.get_world_size()}")


def setup_model(model: PreTrainedModel) -> PreTrainedModel:

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device('cuda', local_rank)

    model.to(device)
    model = DDP(model, device_ids=[local_rank],find_unused_parameters=True) 

    return model


def get_device():
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device('cuda', local_rank)
    return device

def init_distribudet_mode_multinode(logger) -> None:

    dist.init_process_group(backend="nccl")

    world_size = dist.get_world_size() 
    global_rank = dist.get_rank()   
    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    logger.info(f"Global rank {global_rank}/{world_size}, local rank {local_rank}")


def get_dataloader_ddp(dataset: Optional[Dataset], data_collator, batch_size: int, is_train: bool=True) -> DataLoader:
    if dataset is not None:

        world_size = dist.get_world_size()
        global_rank = dist.get_rank()

        sampler = DistributedSampler(dataset=dataset, num_replicas=world_size, rank=global_rank, shuffle=is_train)
        dataloader = DataLoader(dataset=dataset, collate_fn=data_collator, sampler=sampler, batch_size=batch_size)

        return dataloader
    else:
        return None


def setup_ddp_training(student_model: PreTrainedModel, teacher_model: PreTrainedModel, train_dataset: Optional[Dataset], test_dataset: Optional[Dataset], eval_dataset: Optional[Dataset],
                        data_collator, batch_size: int, logger) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    init_distribudet_mode_multinode(logger)
    setup_model(student_model)
    setup_model(teacher_model)

    train_dataloader = get_dataloader_ddp(train_dataset, data_collator=data_collator, batch_size=batch_size)
    test_dataloader = get_dataloader_ddp(test_dataset,data_collator=data_collator, batch_size=batch_size, is_train=False)
    eval_dataloader = get_dataloader_ddp(eval_dataset, data_collator=data_collator, batch_size=batch_size, is_train=False)

    return train_dataloader, test_dataloader, eval_dataloader


def setup_ddp_training_ppo(student_model: PreTrainedModel, teacher_model: PreTrainedModel, ppo_chooser, train_dataset: Optional[Dataset], test_dataset: Optional[Dataset], eval_dataset: Optional[Dataset],
                        data_collator, batch_size: int, logger) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    init_distribudet_mode_multinode(logger)
    setup_model(student_model)
    setup_model(teacher_model)
    setup_model(ppo_chooser)

    train_dataloader = get_dataloader_ddp(train_dataset, data_collator=data_collator, batch_size=batch_size)
    test_dataloader = get_dataloader_ddp(test_dataset,data_collator=data_collator, batch_size=batch_size, is_train=False)
    eval_dataloader = get_dataloader_ddp(eval_dataset, data_collator=data_collator, batch_size=batch_size, is_train=False)

    return train_dataloader, test_dataloader, eval_dataloader


def setup_ddp_training_sd(student_model: PreTrainedModel, teacher_model: PreTrainedModel, train_dataset: Optional[Dataset], test_dataset: Optional[Dataset], eval_dataset: Optional[Dataset],
                        data_collator, batch_size: int, logger) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    init_distribudet_mode_multinode(logger)
    setup_model(student_model)
    setup_model(teacher_model)

    train_dataloader = get_dataloader_ddp(train_dataset, data_collator=data_collator, batch_size=batch_size)
    test_dataloader = get_dataloader_ddp(test_dataset,data_collator=data_collator, batch_size=batch_size, is_train=False)
    eval_dataloader = get_dataloader_ddp(eval_dataset, data_collator=data_collator, batch_size=batch_size, is_train=False)

    return train_dataloader, test_dataloader, eval_dataloader

    


def distributed_cleanup() -> None:
    torch.cuda.empty_cache()
    dist.destroy_process_group()