from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
import torch
import torch.nn as nn


def main():
    dnabert6 = AutoModelForMaskedLM.from_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/DNABERT-6')
    print(dnabert6)

    emb = dnabert6.get_input_embeddings().weight.data 
    vocab_size, emb_dim = emb.shape
   
    new_embs = emb.new_zeros((4107, emb_dim))
    
    pad_emb = emb[0]
    unk_emb = emb[1]
    cls_emb = emb[2]
    sep_emb = emb[3]
    mask_emb = emb[4]

    new_embs[0] = unk_emb
    new_embs[1] = pad_emb
    new_embs[2] = mask_emb
    new_embs[3] = cls_emb

    new_embs[6:4102] = emb[5:]

    actual_par = nn.Embedding(4107, emb_dim)
    actual_par.weight = nn.Parameter(new_embs)
    actual_par.weight.requires_grad = True

    dnabert6.set_input_embeddings(actual_par)

    final_embs = dnabert6.get_input_embeddings().weight.data 

    print(final_embs.shape)


    dnabert6.save_pretrained('/home/share/huadjyin/home/nemanjaudovic/projects/1student_model/outputs/huggingface_models/DNABERT-6_teacher')




    


if __name__ == '__main__':
    main()