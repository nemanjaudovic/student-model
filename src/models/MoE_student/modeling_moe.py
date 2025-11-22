import math
import json
from typing import List, Optional, Tuple, Union
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss, SiLU
from torch.distributions import Categorical
from transformers import PreTrainedTokenizer
from transformers.file_utils import (
    add_code_sample_docstrings,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPastAndCrossAttentions,
    BaseModelOutputWithPoolingAndCrossAttentions,
    MaskedLMOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
)
from transformers.modeling_utils import (
    PreTrainedModel,
    find_pruneable_heads_and_indices,
    prune_linear_layer,
)
from transformers.utils import logging
from safetensors.torch import load_file
from transformers import AutoModelForMaskedLM
from ..esm2.modeling_esm_nt_v2 import EsmForMaskedLM
from ..esm2.esm_config import EsmConfig
from .moe_config import MoEStudentConfig
from .layers import SelfAttention, ConvMixer, BiLSTMMixer, RotaryEmbeddingNoAtt
from icecream import ic

from ..hyenadna.modeling_hyena import HyenaOperator
from ..mamba.mamba import MambaBlock

import pickle

def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_mamba_from_config(config):
    return MambaBlock(d_input=config.d_input,
                      d_discr=config.d_discr,
                      d_model=config.d_model,
                      d_state=config.d_state,
                      ker_size=config.ker_size,
                      parallel=config.parallel)


def gelu(x):
    """
    This is the gelu implementation from the original ESM repo. Using F.gelu yields subtly wrong results.
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class GatedEmbeddingLayer(torch.nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.vocab_sizes = config.vocab_sizes
        self.hidden_size = config.hidden_size
        self.att_config = config.embedding_att_config

        assert len(self.vocab_sizes) == 3, "Embedding layer supports 3 tokenizers only"

        self.token_embedding_1mer = nn.Embedding(config.vocab_sizes[0], config.hidden_size, padding_idx=config.pad_token_id)
        self.token_embedding_6mer = nn.Embedding(config.vocab_sizes[1], config.hidden_size, padding_idx=config.pad_token_id)
        self.token_embedding_bpe = nn.Embedding(config.vocab_sizes[2], config.hidden_size, padding_idx=config.pad_token_id)

        self.gating_network = nn.Sequential(
            nn.Linear(config.hidden_size * 3, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, 3)
        )

        self.attention_head = SelfAttention(self.att_config)

    
    def forward(
            self,
            input_ids_1mer,
            input_ids_6mer,
            input_ids_bpe,
            attention_mask=None,
            ):
        # input ids (batch_size, seq_len)

        token_embs_1mer_mean = torch.mean(self.token_embedding_1mer(input_ids_1mer), dim=1).detach() # (batch_size, hidden_size)
        token_embs_6mer_mean = torch.mean(self.token_embedding_6mer(input_ids_6mer), dim=1).detach()
        token_embs_bpe_mean = torch.mean(self.token_embedding_bpe(input_ids_bpe), dim=1).detach()

        gate_input = torch.cat([token_embs_1mer_mean, token_embs_6mer_mean, token_embs_bpe_mean], dim=-1) # (batch_size, 3 * hidden_size)
        gate_logits = self.gating_network(gate_input)

        gate_probs = F.softmax(gate_logits, dim=-1)
        tokenizer_idx = torch.argmax(gate_probs, dim=-1) # (batch_size, 1)

        if tokenizer_idx.item() == 0:
            embeddings = torch.zeros(input_ids_1mer.shape[0], input_ids_1mer.shape[1], self.hidden_size, device=input_ids_1mer.device)
        elif tokenizer_idx.item() == 1:
            embeddings = torch.zeros(input_ids_6mer.shape[0], input_ids_6mer.shape[1], self.hidden_size, device=input_ids_1mer.device)
        elif tokenizer_idx.item() == 2:
            embeddings = torch.zeros(input_ids_bpe.shape[0], input_ids_bpe.shape[1], self.hidden_size, device=input_ids_1mer.device)
        

        for idx in range(3):
            mask = (tokenizer_idx == idx)
            if mask.any():
                indices = mask.nonzero(as_tuple=True)[0]

                if idx == 0:  # 1-mer tokenizer
                    embeddings_selected = self.token_embedding_1mer(input_ids_1mer[indices])
                elif idx == 1:  # 6-mer tokenizer
                    embeddings_selected = self.token_embedding_6mer(input_ids_6mer[indices])
                else:  # bpe tokenizer
                    embeddings_selected = self.token_embedding_bpe(input_ids_bpe[indices])

                embeddings[indices] = embeddings_selected


        return embeddings, gate_probs, tokenizer_idx
    
class EmbeddingLayer(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.word_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_embedding = RotaryEmbeddingNoAtt(config.hidden_size)

    def forward(self, input_ids):
        embeddings = self.word_embedding(input_ids)
        embeddings = self.rotary_embedding(embeddings).squeeze(0)
        return embeddings




# class MoEMixerLayer(nn.Module):
#     def __init__(self, config: MoEStudentConfig):
#         super().__init__()
#         self.gate = nn.Linear(config.hidden_size, 5)
#         self.transformer_mixer = SelfAttention(config.transformer_layer_config)
#         self.conv_mixer = ConvMixer(config.cnn_layer_config)
#         self.bilstm_mixer = BiLSTMMixer(config.lstm_layer_config)
#         self.hyena_mixer = HyenaOperator(config.hyena_layer_config)
#         self.mamba_mixer = create_mamba_from_config(config.mamba_layer_config)

#         self.mixers = nn.ModuleList([self.transformer_mixer, self.conv_mixer, self.bilstm_mixer, self.hyena_mixer, self.mamba_mixer])

#         self.dense_after = nn.Linear(config.hidden_size, config.hidden_size)
#         self.norm_after = nn.LayerNorm(config.hidden_size)


#     def forward(self, hidden_states):
#         # input_ids = (batch_size, seq_len, emb_dim)
#         mean_emb = torch.mean(hidden_states, dim=1) # (batch_size, emb_dim)
#         gate_logits = F.softmax(self.gate(mean_emb), dim=-1) # (batch_size, 5)
#         gate_ids = torch.argmax(gate_logits, dim=-1) # (batch_size, 1)
#         outputs = torch.zeros_like(hidden_states)

#         for i in range(hidden_states.shape[0]): 
#             idx = gate_ids[i].item()
#             mixer_output = self.mixers[idx](hidden_states[i, :, :].unsqueeze(0))

#             if isinstance(mixer_output, tuple):
#                 outputs[i, :, :] = mixer_output[0]
#             else:
#                 outputs[i, :, :] = mixer_output
            
#         outputs = self.dense_after(outputs) + hidden_states
#         outputs = self.norm_after(outputs)
        
#         outputs = (outputs,)
#         expert_usage_counts = torch.zeros(5)
#         if expert_usage_counts is not None:
#             # expert_usage_counts: Tensor(num_experts,) initialized to zero
#             for idx in gate_ids:
#                 expert_usage_counts[idx] += 1

#         outputs = outputs + (expert_usage_counts, )    

#         return outputs

class MoEMixerLayer(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, 5)
        self.mixers = nn.ModuleList([
            SelfAttention(config.transformer_layer_config),
            ConvMixer(config.cnn_layer_config),
            BiLSTMMixer(config.lstm_layer_config),
            HyenaOperator(config.hyena_layer_config),
            create_mamba_from_config(config.mamba_layer_config)
        ])
        self.dense_after = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm_after = nn.LayerNorm(config.hidden_size)

    def forward(self, hidden_states):
        mean_emb = hidden_states.mean(dim=1)       # (batch_size, emb_dim)
        gate_logits = self.gate(mean_emb)          # (batch_size, num_experts)
        gate_probs = F.softmax(gate_logits, dim=-1)  

        mean_probs = torch.mean(gate_probs, dim=0) # (num_experts,)    
        E = gate_probs.size(-1)
        uniform = torch.full_like(mean_probs, fill_value=1/E)
        balance_loss = F.kl_div((mean_probs + 1e-8).log(), uniform, reduction='sum')

        topk_probs, topk_indices = gate_probs.topk(k=2, dim=-1)  # (batch_size, 2)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True) 

        outputs = torch.zeros_like(hidden_states)
        
        for expert_idx, expert in enumerate(self.mixers):
            batch_indices = (topk_indices == expert_idx).nonzero(as_tuple=True)[0] # (batch_size,) - tensor that has elements representing indices of data that this expert should take
            
            if batch_indices.numel() == 0:
                continue  

            # select inputs for the current expert
            selected_inputs = hidden_states[batch_indices]

            # expert forward
            expert_out = expert(selected_inputs)
            if isinstance(expert_out, tuple):
                expert_out = expert_out[0]

            # Iterate just over samples that this expert should process and combine outputs weighted by gate probabilities
            for idx, batch_idx in enumerate(batch_indices):
                pos = (topk_indices[batch_idx] == expert_idx).nonzero(as_tuple=True)[0] # this gets if this expert was at 1st or 2nd position(for top 2)
                prob = topk_probs[batch_idx, pos]   # this gets prob that this expert got
                outputs[batch_idx] += prob * expert_out[idx]

        outputs = self.dense_after(outputs) + hidden_states
        outputs = self.norm_after(outputs)

        # optional: stats about expert usage
        expert_usage_counts = torch.zeros(len(self.mixers), device=hidden_states.device)
        for idx in topk_indices.view(-1):
            expert_usage_counts[idx] += 1
        
        return outputs, expert_usage_counts, balance_loss
    

class GLUProcessingLayer(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.dense_gate = nn.Linear(config.hidden_size, config.intermediate_size * 2)
        self.activation = nn.GELU()
        self.sigmoid = nn.Sigmoid()

        self.dense_output = nn.Linear(config.intermediate_size, config.hidden_size)

        self.layer_norm = nn.LayerNorm(config.hidden_size)


    def forward(self, hidden_states):
        input_hidden_states = hidden_states
        hidden_states = self.dense_gate(hidden_states) # (batch_size, seq_len, intermediate_size * 2)

        # GLU
        x1, x2 = hidden_states.split(int(hidden_states.size(-1) / 2), -1)
        #x2 = self.sigmoid(x2)
        hidden_states = self.activation(x1) * x2 # (batch_size, seq_len, intermediate_size)

        hidden_states = self.dense_output(hidden_states) + input_hidden_states # (batch_size, seq_len, hidden_size)
        hidden_states = self.layer_norm(hidden_states)

        return hidden_states
    

class MoELayer(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()

        self.mixer = MoEMixerLayer(config)
        self.mlp = GLUProcessingLayer(config)
        self.alpha_param = nn.Parameter(torch.tensor(0.5)) # Learnable gating

    def forward(self, hidden_states, expert_usage_counts=None, balance_loss=None):
        mixer_outputs, prev_expert_usage_counts, prev_balance_loss = self.mixer(hidden_states)
        alpha = torch.sigmoid(self.alpha_param)  # Learned adaptive gate

        mlp_output = self.mlp(mixer_outputs)
        hidden_states = mlp_output + alpha * mixer_outputs + (1 - alpha) * hidden_states

        if prev_expert_usage_counts is not None and expert_usage_counts is not None:
            expert_usage_counts += prev_expert_usage_counts

        if balance_loss is None and prev_balance_loss is not None:
            balance_loss = prev_balance_loss
        else:
            balance_loss += prev_balance_loss

        return (hidden_states, expert_usage_counts, balance_loss)
    

class MoEEncoder(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()

        self.encoder = nn.ModuleList([
            MoELayer(config) for _ in range(config.num_layers)
        ])

    def forward(self, hidden_states, expert_usage_counts=None):
        balance_loss = None
        for layer in self.encoder:
            hidden_states, expert_usage_counts, curr_balance_loss = layer(hidden_states, expert_usage_counts) 
            if balance_loss is None:
                balance_loss = curr_balance_loss
            else:
                balance_loss += curr_balance_loss

        return (hidden_states, expert_usage_counts, balance_loss)

class MoEStudentModel(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.embedding = EmbeddingLayer(config)
        self.encoder = MoEEncoder(config)

    def forward(self, input_ids):
        embs = self.embedding(input_ids)
        counts = torch.zeros(5, device=embs.device)
        outputs, new_counts, balance_loss = self.encoder(embs, counts)

        return outputs, new_counts, balance_loss
    


class MoEMixerLayerV2(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, 5)
        self.mixers = nn.ModuleList([
            SelfAttention(config.transformer_layer_config),
            ConvMixer(config.cnn_layer_config),
            HyenaOperator(config.hyena_layer_config),
            SelfAttention(config.transformer_layer_config),
            ConvMixer(config.cnn_layer_config)
        ])
        self.dense_after = nn.Linear(config.hidden_size, config.hidden_size)
        self.norm_after = nn.LayerNorm(config.hidden_size)

    def forward(self, hidden_states):
        mean_emb = hidden_states.mean(dim=1)       # (batch_size, emb_dim)
        gate_logits = self.gate(mean_emb)          # (batch_size, num_experts)
        gate_probs = F.softmax(gate_logits, dim=-1)  

        mean_probs = torch.mean(gate_probs, dim=0)  # (num_experts,)    
        E = gate_probs.size(-1)
        uniform = torch.full_like(mean_probs, fill_value=1/E)
        balance_loss = F.kl_div(mean_probs.log(), uniform, reduction='sum')

        topk_probs, topk_indices = gate_probs.topk(k=2, dim=-1)  # (batch_size, 2)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True) 

        outputs = torch.zeros_like(hidden_states)
        
        for expert_idx, expert in enumerate(self.mixers):
            batch_indices = (topk_indices == expert_idx).nonzero(as_tuple=True)[0] # (batch_size,) - tensor that has elements representing indices of data that this expert should take
            
            if batch_indices.numel() == 0:
                continue  

            # select inputs for the current expert
            selected_inputs = hidden_states[batch_indices]

            # expert forward
            expert_out = expert(selected_inputs)
            if isinstance(expert_out, tuple):
                expert_out = expert_out[0]

            # Iterate just over samples that this expert should process and combine outputs weighted by gate probabilities
            for idx, batch_idx in enumerate(batch_indices):
                pos = (topk_indices[batch_idx] == expert_idx).nonzero(as_tuple=True)[0] # this gets if this expert was at 1st or 2nd position(for top 2)
                prob = topk_probs[batch_idx, pos]   # this gets prob that this expert got
                outputs[batch_idx] += prob * expert_out[idx]

        outputs = self.dense_after(outputs) + hidden_states
        outputs = self.norm_after(outputs)

        # optional: stats about expert usage
        expert_usage_counts = torch.zeros(len(self.mixers), device=hidden_states.device)
        for idx in topk_indices.view(-1):
            expert_usage_counts[idx] += 1
        
        return outputs, expert_usage_counts, balance_loss
    
    

class MoELayerV2(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()

        self.mixer = MoEMixerLayerV2(config)
        self.mlp = GLUProcessingLayer(config)
        self.alpha_param = nn.Parameter(torch.tensor(0.5)) # Learnable gating

    def forward(self, hidden_states, expert_usage_counts=None, balance_loss=None):
        mixer_outputs, prev_expert_usage_counts, prev_balance_loss = self.mixer(hidden_states)
        alpha = torch.sigmoid(self.alpha_param)  # Learned adaptive gate

        mlp_output = self.mlp(mixer_outputs)
        hidden_states = mlp_output + alpha * mixer_outputs + (1 - alpha) * hidden_states

        if prev_expert_usage_counts is not None and expert_usage_counts is not None:
            expert_usage_counts += prev_expert_usage_counts

        if balance_loss is None and prev_balance_loss is not None:
            balance_loss = prev_balance_loss
        else:
            balance_loss += prev_balance_loss

        return (hidden_states, expert_usage_counts, balance_loss)
    

class MoEEncoderV2(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()

        self.encoder = nn.ModuleList([
            MoELayerV2(config) for _ in range(config.num_layers)
        ])

    def forward(self, hidden_states, expert_usage_counts=None):
        balance_loss = None
        for layer in self.encoder:
            hidden_states, expert_usage_counts, curr_balance_loss = layer(hidden_states, expert_usage_counts) 
            if balance_loss is None:
                balance_loss = curr_balance_loss
            else:
                balance_loss += curr_balance_loss

        return (hidden_states, expert_usage_counts, balance_loss)
    

class MoEStudentModelV2(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.embedding = EmbeddingLayer(config)
        self.encoder = MoEEncoderV2(config)

    def forward(self, input_ids):
        embs = self.embedding(input_ids)
        counts = torch.zeros(5, device=embs.device)
        outputs, new_counts, balance_loss = self.encoder(embs, counts)

        return outputs, new_counts, balance_loss
    

class LMHead(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden_size = config.hidden_size
        hidden_size = 1024
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)

        self.decoder = nn.Linear(hidden_size, config.vocab_size)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, features):
        x = self.dense(features)
        x = gelu(x)
        x = self.layer_norm(x)

        # project back to size of vocabulary with bias
        x = self.decoder(x) + self.bias
        return x


class MoEStudentModelForMLM(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = MoEStudentModel(config)
        self.lm_head = LMHead(config)
        self.config = config
    
    def forward(self, input_ids, labels=None):
        embs, counts, balance_loss = self.model(input_ids)
        logits = self.lm_head(embs)
        
        masked_lm_loss = None
        if labels is not None:
            assert ((labels >= -100) & (labels < 4107)).all(),  f"Labels should be in range [0, 4107) or -100, but got {labels}"
            loss_fct = CrossEntropyLoss(ignore_index=-100)

            labels = labels.to(logits.device)
            masked_lm_loss = loss_fct(
                logits.view(-1, self.config.vocab_size), labels.view(-1)
            )
        return masked_lm_loss, logits, embs, counts, balance_loss


class MoEStudentModelForMLMV2(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = MoEStudentModelV2(config)
        self.lm_head = LMHead(config)
        self.config = config
    
    def forward(self, input_ids, labels=None):
        embs, counts, balance_loss = self.model(input_ids)
        logits = self.lm_head(embs)
        
        masked_lm_loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-100)

            labels = labels.to(logits.device)
            masked_lm_loss = loss_fct(
                logits.view(-1, self.config.vocab_size), labels.view(-1)
            )
        return masked_lm_loss, logits, embs, counts, balance_loss

class NT_V2_50M_teacher(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with open('/home/share/huadjyin/home/nemanjaudovic/projects/DNA_LLM/outputs/pretrain/NT_V2_50M_ms_MLM/config.json', 'r') as f:
                config_dict = json.load(f)
        nt_ms_v2_50_config = EsmConfig(**config_dict)
        self.model = EsmForMaskedLM(nt_ms_v2_50_config)
        weights_path = '/home/share/huadjyin/home/nemanjaudovic/projects/DNA_LLM/outputs/pretrain/NT_V2_50M_ms_MLM/model.safetensors'
        weights = load_file(weights_path)
        self.model.load_state_dict(weights)
        self.model.eval()
        del weights

    def forward(self, input_ids):
        with torch.no_grad():
            output = self.model(input_ids, output_hidden_states=True)
            logits = output['logits']
            embs = output['hidden_states'][-1]

        return logits, embs
    
class NT_V2_500M_teacher(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)

        with open('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_500M_ms_MLM/config.json', 'r') as f:
                config_dict = json.load(f)
        nt_ms_v2_500_config = EsmConfig(**config_dict)
        self.model = EsmForMaskedLM(nt_ms_v2_500_config)
        self.model.eval()

        weights_path = '/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_500M_ms_MLM/model.safetensors'
        weights = load_file(weights_path)
        self.model.load_state_dict(weights)
        del weights

        with open("/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/teacher_mean_pca.pkl", "rb") as f:
            self.pca = pickle.load(f)

        self.projection = nn.Linear(nt_ms_v2_500_config.hidden_size, config.hidden_size)

    def forward(self, input_ids):
        output = self.model(input_ids, output_hidden_states=True)
        logits = output['logits']
        embs = output['hidden_states'][-1]
        # mean_emb = embs.mean(dim=1).cpu().numpy()
        # mean_emb = self.pca.transform(mean_emb)
        # mean_emb = torch.from_numpy(mean_emb).to(input_ids.device).clone()

        return logits, embs
    
class NT_V2_100M_teacher(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)

        with open('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_100M_ms_MLM/config.json', 'r') as f:
                config_dict = json.load(f)
        nt_ms_v2_100_config = EsmConfig(**config_dict)
        self.model = EsmForMaskedLM(nt_ms_v2_100_config)
        self.model.eval()

        weights_path = '/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_100M_ms_MLM/pytorch_model.bin'
        weights = torch.load(weights_path)
        self.model.load_state_dict(weights)
        del weights

        self.projection = nn.Linear(nt_ms_v2_100_config.hidden_size, config.hidden_size)

    def forward(self, input_ids):
        with torch.no_grad():
            output = self.model(input_ids, output_hidden_states=True)
            logits = output['logits']
            embs = output['hidden_states'][-1]
        embs = self.projection(embs)

        return logits, embs
    

class NT_V2_250M_teacher(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)

        with open('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_250M_ms_MLM/config.json', 'r') as f:
                config_dict = json.load(f)
        nt_ms_v2_250_config = EsmConfig(**config_dict)
        self.model = EsmForMaskedLM(nt_ms_v2_250_config)
        self.model.eval()

        weights_path = '/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V2_250M_ms_MLM/pytorch_model.bin'
        weights = torch.load(weights_path)
        self.model.load_state_dict(weights)
        del weights

        self.projection = nn.Linear(nt_ms_v2_250_config.hidden_size, config.hidden_size)

    def forward(self, input_ids):
        with torch.no_grad():
            output = self.model(input_ids, output_hidden_states=True)
            logits = output['logits']
            embs = output['hidden_states'][-1]
        embs = self.projection(embs)

        return logits, embs


class NT_V1_500M_H_teacher(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = AutoModelForMaskedLM.from_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V1_Human_MLM_teacher')
        self.model.eval()

        self.projection = nn.Linear(self.model.config.hidden_size, config.hidden_size)

    def forward(self, input_ids):
        with torch.no_grad():
            output = self.model(input_ids, output_hidden_states=True)
            logits = output['logits']
            embs = output['hidden_states'][-1]
        embs = self.projection(embs)

        return logits, embs
    

class NT_V1_MS_teacher(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = AutoModelForMaskedLM.from_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V1_2.5B_MLM')
        self.model.eval()

        self.projection = nn.Linear(self.model.config.hidden_size, config.hidden_size)

    def forward(self, input_ids):
        with torch.no_grad():
            output = self.model(input_ids, output_hidden_states=True)
            logits = output['logits']
            embs = output['hidden_states'][-1]
        embs = self.projection(embs)

        return logits, embs
    

class MultiTeacherNT(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        nt_ms_v2_250 = NT_V2_250M_teacher(config)
        nt_ms_v2_100 = NT_V2_100M_teacher(config)
        nt_ms_v2_50 = NT_V2_50M_teacher(config)
        nt_ms_v2_500 = NT_V2_500M_teacher(config)

        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size

        self.teacher_models = nn.ModuleList([
            nt_ms_v2_250, nt_ms_v2_50, nt_ms_v2_500, nt_ms_v2_100
        ])


    def forward(self, input_ids, teacher_idx):
        device = input_ids.device
        batch_size = input_ids.size(0)

        # placeholders for final outputs
        logits_out = torch.zeros((batch_size, input_ids.size(1), self.vocab_size), device=device)
        embs_out = torch.zeros((batch_size, input_ids.size(1), self.hidden_size), device=device)

        for idx, teacher in enumerate(self.teacher_models):
            mask = (teacher_idx == idx)
            selected_indices = mask.nonzero(as_tuple=True)[0]

            if selected_indices.numel() == 0:
                continue  # No samples for this teacher, skip.

            # Gather samples selected for current teacher
            input_ids_selected = input_ids[selected_indices]

            # Forward pass for these samples
            logits, embs = teacher(input_ids_selected)

            # Place results back into their original batch positions
            logits_out[selected_indices] = logits
            embs_out[selected_indices] = embs

        return logits_out, embs_out


class PPOChooser(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decider = nn.Sequential(
            nn.Linear(2 * config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, 3),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(2 * config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, 1)  
        )
    def forward(self, student_embs): 
        mean_emb = student_embs.mean(dim=1)  # (batch_size, )        
        cls_emb = student_embs[:, 0, :]               
        deciding_emb = torch.cat((mean_emb, cls_emb), dim=-1) 

        logits = self.decider(deciding_emb)        
        distr = Categorical(logits=logits)              # policy distribution (batch_size,)?
        teacher_idx = distr.sample()                    # (batch_size,) - sample actions

        critic_values = self.critic_net(deciding_emb).squeeze(-1)  # (batch_size,)

        return teacher_idx, critic_values, distr


class GatedAttnConvMixer(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.mixer = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            ConvMixer(config.cnn_layer_config),
            nn.GELU()
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            SelfAttention(config.transformer_layer_config),
            nn.Sigmoid()
            )
    
    def forward(self, prev_hidden_states, prev_gate_output):
        # prev_hidden_states: (batch_size, seq_len, hidden_size)
        # prev_gate_output: (batch_size, seq_len, hidden_size)
        
        g = self.gate(prev_gate_output)
        f = self.mixer(prev_hidden_states)
        hidden_states = f * g + prev_hidden_states  # gated residual connection
        gate_output = g + prev_gate_output  # gated residual connection

        return hidden_states, gate_output

class GatedConvAttnMixer(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.mixer = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            SelfAttention(config.transformer_layer_config),
            nn.GELU()
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            ConvMixer(config.cnn_layer_config),
            nn.Sigmoid()
        )

        
    def forward(self, prev_hidden_states, prev_gate_output):
        # prev_hidden_states: (batch_size, seq_len, hidden_size)
        # prev_gate_output: (batch_size, seq_len, hidden_size)
        
        g = self.gate(prev_gate_output)
        f = self.mixer(prev_hidden_states)
        hidden_states = f * g + prev_hidden_states  # gated residual connection
        gate_output = g + prev_gate_output  # gated residual connection

        return hidden_states, gate_output


class GatedMixer(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.gated_attn_conv_mixer = GatedAttnConvMixer(config)
        self.gated_conv_attn_mixer = GatedConvAttnMixer(config)


    def forward(self, prev_hidden_states, prev_gate_output):
        # prev_hidden_states: (batch_size, seq_len, hidden_size)
        # prev_gate_output: (batch_size, seq_len, hidden_size)
        
        hidden_states, gate_outputs = self.gated_attn_conv_mixer(prev_hidden_states, prev_gate_output)
        hidden_states, gate_outputs = self.gated_conv_attn_mixer(hidden_states, gate_outputs)

        hidden_states = hidden_states + prev_hidden_states
        gate_outputs = gate_outputs + prev_gate_output

        return hidden_states, gate_outputs


class GLayer(nn.Module):
    def __init__(self, config:MoEStudentConfig):
        super().__init__()
        self.mixer = GatedMixer(config)
        self.mlp = GLUProcessingLayer(config)
        self.alpha_param = nn.Parameter(torch.tensor(0.5))
        self.beta_param = nn.Parameter(torch.tensor(0.5))

    def forward(self, prev_hidden_states, prev_gate_output):
        hidden_states, gate_outputs = self.mixer(prev_hidden_states, prev_gate_output)
        alpha = torch.sigmoid(self.alpha_param)
        beta = torch.sigmoid(self.beta_param)

        mlp_output = self.mlp(hidden_states)
        hidden_states = mlp_output + alpha * hidden_states + (1 - alpha) * prev_hidden_states
        gate_outputs = gate_outputs + beta * gate_outputs + (1 - beta) * prev_gate_output

        return hidden_states, gate_outputs

class GEncoder(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.encoder = nn.ModuleList([GLayer(config) for _ in range(config.num_layers)])

    def forward(self, hidden_states, gate_outputs):
        for layer in self.encoder:
            hidden_states, gate_outputs = layer(hidden_states, gate_outputs)

        return hidden_states, gate_outputs

class GStudentModel(nn.Module):
    def __init__(self, config: MoEStudentConfig):
        super().__init__()
        self.embedding = EmbeddingLayer(config)
        self.encoder = GEncoder(config)
        self.first_h = nn.Linear(config.hidden_size, config.hidden_size)
        self.first_g = nn.Linear(config.hidden_size, config.hidden_size)
        self.last_proj = nn.Linear(config.hidden_size, 1024)

    def forward(self, input_ids):
        embs = self.embedding(input_ids)
        h = self.first_h(embs)
        g = self.first_g(embs)

        outputs, gate_outputs = self.encoder(h, g)
        outputs = self.last_proj(outputs)
        return outputs
    
class GStudentModelForLM(nn.Module):
    def __init__(self, config: MoEStudentConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = GStudentModel(config)
        self.lm_head = LMHead(config)
        self.config = config
    
    def forward(self, input_ids, labels=None):
        embs= self.model(input_ids)
        logits = self.lm_head(embs)
        
        masked_lm_loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss(ignore_index=-100)

            labels = labels.to(logits.device)
            masked_lm_loss = loss_fct(
                logits.view(-1, self.config.vocab_size), labels.view(-1)
            )
        return masked_lm_loss, logits, embs
