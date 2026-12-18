import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data import data_todo1 as tokens
from data.DataHelper import seq_LabelDT
from data.label_util import encode
from model.local_d2t import MolTransModel

VARIANTS = ('full','conv','gate','project','char','short','half_bpe')

def inputs(drugs, targets, variant):
    stats = {}
    def build(items, drug):
        bpe, vocab, width = ((tokens.drug_bpe,tokens.drug_idx,50) if drug else
                             (tokens.target_bpe,tokens.target_idx,545))
        if variant == 'half_bpe':
            from subword_nmt.apply_bpe import BPE
            filename = 'drug_bpe_chembl_freq_100.txt' if drug else 'target_bpe_uniprot_freq_500.txt'
            with open('vocabulary/'+filename, encoding='utf8') as file:
                bpe = BPE(file, merges=len(bpe.bpe_codes)//2, separator='')
        limit = width//2 if variant=='short' else width
        result = np.zeros((len(items),width), dtype=np.int64)
        mask = np.zeros_like(result)
        sizes = []
        for k, seq in enumerate(items):
            if variant == 'char':
                ids = seq_LabelDT(seq,'A',len(seq),1)[0] if drug else seq_LabelDT('C',seq,1,len(seq))[1]
            else:
                ids = [vocab[x] for x in bpe.process_line(seq).split()]
            assert ids
            sizes.append(len(ids))
            n = min(len(ids),limit)
            result[k,:n] = ids[:n]
            mask[k,:n] = 1
        stats['drug' if drug else 'target'] = dict(limit=limit, observed_tokens=len(np.unique(result[mask==1])),
            truncated=int((np.array(sizes)>limit).sum()),entities=len(items))
        return torch.from_numpy(result), torch.from_numpy(mask)
    d,dm = build(drugs,True)
    t,tm = build(targets,False)
    dc,dc_mask = encode([seq_LabelDT(x,'A',100,1000)[0] for x in drugs],100)
    tc,tc_mask = encode([seq_LabelDT('C',x,100,1000)[1] for x in targets],1000)
    return [v.cuda() for v in (d,t,dm,tm,dc,tc,dc_mask,tc_mask)], stats

class Fusion(nn.Module):
    def __init__(self,width,mode):
        super().__init__()
        self.mode = mode
        self.linear = nn.Linear(width,width)
    def forward(self,module,inputs,output):
        # PositionalEncoding returns [B,L,C]; the original model then mean pools.
        if self.mode == 'project':
            return self.linear(output.mean(1,keepdim=True))
        return output * torch.sigmoid(self.linear(output.mean(1,keepdim=True)))

def network(variant):
    config = json.loads(Path('config.json').read_text())
    config['layer_size'] = 2
    model = MolTransModel(config)
    if variant=='conv':
        model.interaction_cnn[1] = nn.Conv2d(32,32,3,padding=1)
    if variant in ('gate','project'):
        model.fusion = Fusion(config['emb_size'],variant)
        for layers in [model.complete_drug_pos_emb,model.complete_target_pos_emb]:
            layers[1].register_forward_hook(model.fusion)
    return model.cuda()

