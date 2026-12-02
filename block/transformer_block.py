from .w_msa_block import WMsaBlock
from .sw_msa_block import SWMsaBlock

import torch
import torch.nn as nn

class TransformerBlock(nn.Module):

    def __init__(self,embed_dim,num_head,hidden_dim,window_size,shift_size,dropout=0.1, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.w_msa=WMsaBlock(embed_dim=embed_dim,num_head=num_head,hidden_dim=hidden_dim,window_size=window_size,dropout=dropout)
        self.sw_msa=SWMsaBlock(embed_dim=embed_dim,num_head=num_head,hidden_dim=hidden_dim,window_size=window_size,shift_size=shift_size,dropout=dropout)


    def forward(self,x:torch.Tensor,w_msa_mask:torch.Tensor,sw_msa_mask:torch.Tensor,relative_position_index:torch.Tensor):
        x=self.w_msa(x,w_msa_mask,relative_position_index)
        x=self.sw_msa(x,sw_msa_mask,relative_position_index)
        return x
