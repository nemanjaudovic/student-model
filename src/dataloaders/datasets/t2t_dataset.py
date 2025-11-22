import logging
import os
import pickle
import random
from typing import List, Dict, Any, Optional, Tuple
from torch.nn.utils.rnn import pad_sequence
from icecream import ic


import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase, DataCollatorForLanguageModeling, DataCollatorWithPadding

DNA_BASES = ["A", "T", "C", "G"]

class T2TDataset(Dataset):
    def __init__(self,
                 dest_path: str,
                 tokenizer: PreTrainedTokenizerBase,
                 dataset_name: str,
                 split: str,
                 max_length: int,
                 seed: int=42,
                 **kwargs):
        super(T2TDataset, self).__init__()
        np.random.seed(seed=seed)
        random.seed(seed)

        data_path = os.path.join(dest_path, dataset_name, split + '.txt')
        assert os.path.exists(data_path), f"Data path {data_path} does not exist."

        with open(data_path, 'r') as f:
            data = f.read().strip().split('\n')

        if 'val' in split and len(data) > 1000:
            logging.info(f"Down sampling {len(data)} to 1000, from {split} dataset")
            data = np.random.choice(data, 1000, False).tolist()

        self.split = split
        self.data = data
        self.max_length = max_length
        self.labels = None
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.mlm = kwargs.get("mlm", False)
        self.mlm_probability = kwargs.get("mlm_probability", 0.15)
        
        self._data_collator = DataCollatorForLanguageModeling(self.tokenizer, mlm=self.mlm,
                                                              mlm_probability=self.mlm_probability)
        
        self.resample()
        self.label_name = self.get_label_name

    def resample(self):
        """Pick a new random subset of 10% from self.data."""
        resample_size = 0.3 if self.split=='train' else 1
        sample_size = int(len(self.data) * resample_size)
        self.sequences = random.sample(self.data, sample_size)


    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        with open(self.sequences[idx], "rb") as f:
            data = pickle.load(f)
        assert "seq" in data, f"seq not in data: {data.keys()}"

        seq = data['seq'].upper()
        if len(data['seq']) > self.max_length:
            start_idx = random.randint(0, len(data['seq']) - self.max_length)
            end_idx = start_idx + self.max_length + 1
            seq = data["seq"][:self.max_length].upper()

        # model_max_len = self.tokenizer.model_max_length
        # seq_ids = self.tokenizer(seq, truncation=True, max_length=model_max_len)["input_ids"]

        #model_max_len = self.tokenizer.model_max_length
        seq_ids = self.tokenizer(seq)["input_ids"]
        if len(seq_ids) > 1000:
            seq_ids = seq_ids[:1000]

        return {
            "input_ids": seq_ids,
            # 'labels': seq_ids,
        }
    
    def data_collator(self, features: List[Dict[str, Any]]):
        return self._data_collator(features)
    
    @property
    def check_label_name(self):
        with open(self.sequences[0], 'rb') as f:
            data = pickle.load(f)
        label_name = None
        check_label_names = ['anno', 'annotation']
        for name in check_label_names:
            if name in data:
                label_name = name
                logging.info(f"{self.__class__.__name__}, get label name: {label_name}")
        return label_name
    
    def _sample_seq(seq: str, max_length: int) -> Tuple[int, int]:
        if len(seq) <= max_length:
            return 0, len(seq)
        start_idx = random.randint(0, len(seq) - max_length)
        return start_idx, start_idx + max_length

    def torch_mask_tokens(self, inputs: Any, special_tokens_mask: Optional[Any] = None) -> Tuple[Any, Any, Any]:
        """
        Prepare masked tokens inputs/labels for masked language modeling: 80% MASK, 10% random, 10% original.
        """

        import torch

        labels = inputs.clone()
        probability_matrix = torch.full(labels.shape, self.mlm_probability)

        if special_tokens_mask is None:
            special_tokens_mask = self.tokenizer.get_special_tokens_mask(inputs.tolist(), already_has_special_tokens=True)
            special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
        else:
            special_tokens_mask = special_tokens_mask.bool()

        probability_matrix.masked_fill_(special_tokens_mask, value=0.0) # This fills probability_matrix tensor inplace(_) with value on mask places
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # We only compute loss on masked tokens

        # replace 80% of input tokens with [MASK]
        indices_replaced = torch.bernoulli(torch.full(labels.shape, fill_value=0.8)).bool() & masked_indices
        inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        # Replace 10% with random token
        indices_random = torch.bernoulli(torch.full(labels.shape, fill_value=0.5)).bool() & masked_indices & ~indices_replaced
        token_range = self.tokenizer.convert_tokens_to_ids(['A', 'C', 'G', 'T', 'N', ".", "N", "<unk>"])
        random_words = torch.randint(min(token_range), max(token_range), labels.shape, dtype=torch.long)
        inputs[indices_random] = random_words[indices_random]

        # Rest 10% we keep input token same
        return inputs, labels, masked_indices
    
    @property
    def get_label_name(self):
        with open(self.sequences[0], "rb") as f:
            data = pickle.load(f)
        label_name = None
        check_label_name = ["anno", "annotation"]
        for name in check_label_name:
            if name in data:
                label_name = name
                logging.info(f"{self.__class__.__name__}, get label name: {label_name}")
        return label_name

class T2TKDDataset(T2TDataset):
    def __init__(self,
                 dest_path: str,
                 tokenizer_teacher: PreTrainedTokenizerBase,
                 tokenizer_student: PreTrainedTokenizerBase,
                 dataset_name: str = 'chunks_9999_0',
                 split: str = 'train',
                 max_length: int = 12000,
                 seed: int=42,
                 **kwargs):
            super().__init__(dest_path, tokenizer_teacher, dataset_name, split, max_length, seed, **kwargs)
            self.epoch_no = 0
            self._data_collator = DataCollatorForKD(tokenizer_teacher)
            self.tokenizer_teacher = tokenizer_teacher
            self.tokenizer_student = tokenizer_student

    
    def __getitem__(self, idx):
        with open(self.sequences[idx], "rb") as f:
            data = pickle.load(f)
        assert "seq" in data, f"seq not in data: {data.keys()}"

        # Load and cut sequence
        seq = data['seq'].upper()        
        if len(data['seq']) > self.max_length:
            seq = data["seq"][:self.max_length].upper()

        # Tokenize sequence
        seq_ids_student = torch.tensor(self.tokenizer_student(seq)["input_ids"], dtype=torch.long)
        seq_ids_teacher = torch.tensor(self.tokenizer_teacher(seq)["input_ids"], dtype=torch.long)
        if len(seq_ids_student) > 2000:
            seq_ids_student = seq_ids_student[:2000]
        if len(seq_ids_teacher) > 2000:
            seq_ids_teacher = seq_ids_teacher[:2000]

        # Mask tokens and add cls tokens to student input
        seq_ids_student = self.tokenizer_student.add_cls_tokens(seq_ids_student)
        seq_ids_student, labels_student, _ = self.torch_mask_tokens(inputs=seq_ids_student)

        return {
            "input_ids_student": seq_ids_student,
            'labels_student': labels_student,
            'input_ids_teacher': seq_ids_teacher,
        }

    def increase_epoch(self) -> None:
        self.epoch_no += 1
        if self.epoch_no >=9:
            self.max_length = 7000
        if self.epoch_no >= 14:
            self.max_length = 8000
        if self.epoch_no >= 19:
            self.max_length = 9000
        if self.epoch_no >= 24:
            self.max_length = 10000
        return 

class T2TKDDataset2(T2TDataset):
    def __init__(self,
                 dest_path: str,
                 tokenizer: PreTrainedTokenizerBase,
                 dataset_name: str = 'chunks_9999_0',
                 split: str = 'train',
                 max_length: int = 12000,
                 seed: int=42,
                 **kwargs):
            super().__init__(dest_path, tokenizer, dataset_name, split, max_length, seed, **kwargs)
            self.epoch_no = 0
            self._data_collator = DataCollatorForKD(tokenizer)

    
    def __getitem__(self, idx):
        with open(self.sequences[idx], "rb") as f:
            data = pickle.load(f)
        assert "seq" in data, f"seq not in data: {data.keys()}"

        # Load and cut sequence
        seq = data['seq'].upper()        
        if len(data['seq']) > self.max_length:
            seq = data["seq"][:self.max_length].upper()

        # Tokenize sequence
        seq_ids_student = torch.tensor(self.tokenizer(seq)["input_ids"], dtype=torch.long)
        seq_ids_teacher = torch.tensor(self.tokenizer(seq)["input_ids"], dtype=torch.long)
        if len(seq_ids_student) > 2000:
            seq_ids_student = seq_ids_student[:2000]
        if len(seq_ids_teacher) > 2000:
            seq_ids_teacher = seq_ids_teacher[:2000]

        # Mask tokens and add cls tokens to student input
        seq_ids_student, labels_student, _ = self.torch_mask_tokens(inputs=seq_ids_student)

        return {
            "input_ids_student": seq_ids_student,
            'labels_student': labels_student,
            'input_ids_teacher': seq_ids_teacher,
        }

    def increase_epoch(self) -> None:
        self.epoch_no += 1
        if self.epoch_no >=10:
            self.max_length = 7000
        if self.epoch_no >= 20:
            self.max_length = 8000
        if self.epoch_no >= 30:
            self.max_length = 9000
        if self.epoch_no >= 40:
            self.max_length = 10000
        return 



class T2TNoisyDataset(T2TDataset):
    def __init__(self,
                 dest_path: str = '/home/share/huadjyin/home/nemanjaudovic/datasets/Homo_sapiens/Tiberius',
                 tokenizer_teacher: PreTrainedTokenizerBase = None,
                 tokenizer_student: PreTrainedTokenizerBase = None,
                 dataset_name: str = 'chunks_9999_0',
                 split: str = 'train',
                 max_length: int = 12000,
                 seed: int=42,
                 noise_prob:float = 0.2,
                 **kwargs):
        super().__init__(dest_path, tokenizer_teacher, dataset_name, split, max_length, seed, **kwargs)
        self.noise_prob = noise_prob
        self._data_collator = DataCollatorForSD(self.tokenizer)
        self.epoch_no = 0
        self.tokenizer_teacher = tokenizer_teacher
        self.tokenizer_student = tokenizer_student

    def __getitem__(self, idx):
        with open(self.sequences[idx], "rb") as f:
            data = pickle.load(f)
        assert "seq" in data, f"seq not in data: {data.keys()}"

        seq = data['seq'].upper()
        seq_student = self.apply_noise(seq)
        if len(data['seq']) > self.max_length:
            seq = seq[:self.max_length]
            seq_student = seq_student[:self.max_length]
        
        seq_ids_teacher = torch.tensor(self.tokenizer_student(seq)["input_ids"], dtype=torch.long)
        seq_ids_student = torch.tensor(self.tokenizer_student(seq_student)["input_ids"], dtype=torch.long)
        

        if len(seq_ids_teacher) > 2000:
            seq_ids_teacher = seq_ids_teacher[:2000]
        if len(seq_ids_student) > 2000:
            seq_ids_student = seq_ids_student[:2000]

        

        seq_ids_student = self.tokenizer_student.add_cls_tokens(seq_ids_student)
        seq_ids_teacher = self.tokenizer_student.add_cls_tokens(seq_ids_teacher)
        seq_ids_teacher_no_mask = seq_ids_teacher

        seq_ids_student, labels_student, _ = self.torch_mask_tokens(inputs=seq_ids_student)
        seq_ids_teacher, labels_teacher, _ = self.torch_mask_tokens(inputs=seq_ids_teacher)


        return {
            "input_ids_teacher": seq_ids_teacher,
            "input_ids_student": seq_ids_student,
            "input_ids_teacher_no_mask": seq_ids_teacher_no_mask,
            'labels_student': labels_student,
            'labels_teacher': labels_teacher,
        }
    
    def apply_noise(self, seq: str) -> str:
        # Probabilities (can tune for your needs)
        p_translocation = 0.15
        p_insertion = 0.15
        p_deletion = 0.15
        p_reverse_complement = 0.1
        mask_ratio = 0.1

        # Always apply masking
        seq = self.mask_sequence(seq, mask_ratio=mask_ratio, mask_token="N")

        # Each augmentation with independent probability
        if random.random() < p_translocation:
            seq = self.translocation(seq)
        if random.random() < p_insertion:
            seq = self.insertion(seq)
        if random.random() < p_deletion:
            seq = self.deletion(seq)
        if random.random() < p_reverse_complement:
            seq = self.reverse_complement(seq)

        return seq

    def random_dna_seq(self, length):
        return ''.join(random.choices(DNA_BASES, k=length))
    

    def mask_sequence(self, seq, mask_ratio=0.3, mask_token="N"):
        seq = list(seq)
        n_mask = int(len(seq) * mask_ratio)
        mask_indices = random.sample(range(len(seq)), n_mask)
        for idx in mask_indices:
            seq[idx] = mask_token  # or you can use '[MASK]' or '0' as appropriate for your tokenizer
        return ''.join(seq)

    def translocation(self, seq):
        if len(seq) < 2:
            return seq
        cut = random.randint(int(len(seq) * 0.3), int(len(seq) * 0.7))
        return seq[cut:] + seq[:cut]
    
    def insertion(self, seq, min_ratio=0.05, max_ratio=0.1):
        insert_len = random.randint(int(len(seq)*min_ratio), int(len(seq)*max_ratio))
        insert_seq = self.random_dna_seq(insert_len)
        pos = random.randint(0, len(seq))
        return seq[:pos] + insert_seq + seq[pos:]
    
    def deletion(self, seq, min_ratio=0.05, max_ratio=0.1):
        del_len = random.randint(int(len(seq)*min_ratio), int(len(seq)*max_ratio))
        if len(seq) <= del_len:
            return seq
        pos = random.randint(0, len(seq)-del_len)
        new_seq = seq[:pos] + seq[pos+del_len:]
        # pad to original length
        pad_seq = self.random_dna_seq(del_len)
        return new_seq + pad_seq

    
    def reverse_complement(self, seq):
        complement = {'A':'T', 'T':'A', 'C':'G', 'G':'C', 'N':'N'}
        return ''.join([complement.get(base, 'N') for base in reversed(seq)])
    

    def increase_epoch(self) -> None:
        self.epoch_no += 1
        if self.epoch_no >=9:
            self.max_length = 7000
        if self.epoch_no >= 14:
            self.max_length = 8000
        if self.epoch_no >= 19:
            self.max_length = 9000
        if self.epoch_no >= 24:
            self.max_length = 10000
        return 
    



class DataCollatorForSD:
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Custom data collator for SD that pads the sequences and returns a batch.
        """
        input_ids_student = [feature['input_ids_student'] for feature in features]
        input_ids_teacher = [feature['input_ids_teacher'] for feature in features]
        input_ids_nt500m = [feature['input_ids_teacher_no_mask'] for feature in features]
        labels_s = [feature.get('labels_student', None) for feature in features]
        labels_t = [feature.get('labels_teacher', None) for feature in features]

        # Pad sequences
        input_ids_student_padded = pad_sequence(input_ids_student, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        input_ids_teacher_padded = pad_sequence(input_ids_teacher, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        input_ids_nt500m_padded = pad_sequence(input_ids_nt500m, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        
        batch = {
            'input_ids_student': input_ids_student_padded,
            'input_ids_teacher': input_ids_teacher_padded,
            'input_ids_teacher_no_mask': input_ids_nt500m_padded
        }
        
        if labels_s[0] is not None:
            labels_s_padded = pad_sequence(labels_s, batch_first=True, padding_value=-100)
            batch['labels_student'] = labels_s_padded
        if labels_t[0] is not None:
            labels_t_padded = pad_sequence(labels_t, batch_first=True, padding_value=-100)
            batch['labels_teacher'] = labels_t_padded
        
        return batch
    

class DataCollatorForKD:
    
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Custom data collator for SD that pads the sequences and returns a batch.
        """
        input_ids_student = [feature['input_ids_student'] for feature in features]
        input_ids_teacher = [feature['input_ids_teacher'] for feature in features]
        labels_s = [feature.get('labels_student', None) for feature in features]

        # Pad sequences
        input_ids_student_padded = pad_sequence(input_ids_student, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        input_ids_teacher_padded = pad_sequence(input_ids_teacher, batch_first=True, padding_value=self.tokenizer.pad_token_id)

        batch = {
            'input_ids_student': input_ids_student_padded,
            'input_ids_teacher': input_ids_teacher_padded,
        }
        
        if labels_s[0] is not None:
            labels_s_padded = pad_sequence(labels_s, batch_first=True, padding_value=-100)
            batch['labels_student'] = labels_s_padded
        
        return batch


if __name__ == "__main__":
    seq = [100, 500, 4107, 100, 300]

    instance = T2TNoisyDataset()

    seq = instance.apply_noise(seq)

    print(seq)



