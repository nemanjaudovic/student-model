from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
import torch
import torch.nn as nn


def main():
    nt_ms_model = AutoModelForMaskedLM.from_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V1_Human_MLM_teacher')
    tokenizer = AutoTokenizer.from_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/DNA_LLM/outputs/pretrain/NT_H_500M_paper_nucleotide_transformer_MLM')
    print(nt_ms_model)


    # emb = nt_ms_model.get_input_embeddings().weight.data 
    # vocab_size, emb_dim = emb.shape
   

    # new_embs = emb.new_zeros((vocab_size + 2, emb_dim))
    # new_embs[:4] = emb[:4].clone()
    # new_embs[6:] = emb[4:4105].clone()
    # actual_par = nn.Embedding(vocab_size + 2, emb_dim)
    # actual_par.weight = nn.Parameter(new_embs)
    # actual_par.weight.requires_grad = True
    # nt_ms_model.set_input_embeddings(actual_par)

    # final_embs = nt_ms_model.get_input_embeddings().weight.data 



    # new_lm_head_decoder = nn.Linear(emb_dim, vocab_size+2, bias=False)

    # old_lm_weight = nt_ms_model.lm_head.decoder.weight.data
    # new_lm_weight = old_lm_weight.new_zeros(vocab_size + 2, emb_dim)
    # new_lm_weight[:4] = old_lm_weight[:4].clone()
    # new_lm_weight[6:] = old_lm_weight[4:].clone()

    # old_lm_bias = nt_ms_model.lm_head.bias.data
    # new_lm_bias = old_lm_bias.new_zeros(vocab_size+2)
    # new_lm_bias[:4] = old_lm_bias[:4].clone()
    # new_lm_bias[6:] = old_lm_bias[4:].clone()

    # new_lm_head_decoder.weight = nn.Parameter(new_lm_weight)
    # new_bias = nn.Parameter(new_lm_bias)

    # nt_ms_model.lm_head.decoder = new_lm_head_decoder
    # nt_ms_model.lm_head.bias = new_bias


    # nt_ms_model.config.vocab_size = vocab_size + 2


    # print(final_embs.shape)
    # print(final_embs[6:] == emb[4:])

    # final_lm_head = nt_ms_model.lm_head
    # print(final_lm_head.decoder.weight.data.shape)
    # print(final_lm_head.bias.data.shape)


    # nt_ms_model.save_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/NT_V1_Human_MLM_teacher')





    


if __name__ == '__main__':
    main()