from backbone import Swin
from pooling import QueryPooling
from head import Head

import torch
import torch.nn as nn



class SwinClassifier(nn.Module):

    def __init__(self,embed_dim,in_channel,patch_size,num_stage,num_class,window_sizes,shift_sizes,num_heads,depths,dropout=0.1,*args, **kwargs):
        super().__init__(*args, **kwargs)

        self.backbone=Swin(embed_dim=embed_dim,in_channel=in_channel,patch_size=patch_size,
                           num_stage=num_stage,window_sizes=window_sizes,shift_sizes=shift_sizes,
                           num_heads=num_heads,depths=depths,dropout=dropout)
        final_dim=embed_dim*(2**(num_stage-1))
        self.pooling=QueryPooling(final_dim,num_heads[-1],dropout)
        self.head=Head(final_dim,num_class)




    def forward(self,x:torch.Tensor):

        state_list=self.backbone(x)
        last_state=state_list[-1]
        state=self.pooling(last_state)
        logits=self.head(state)
        return logits
