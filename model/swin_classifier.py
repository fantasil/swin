from backbone import Swin
from head import Head

import torch
import torch.nn as nn


class SwinClassifier(nn.Module):

    def __init__(self,embed_dim,window_size,in_channel,patch_size,num_stage,num_class,*args, **kwargs):
        super().__init__(*args, **kwargs)

        self.backbone=Swin(embed_dim,window_size,in_channel,patch_size,num_stage)
        final_dim=embed_dim*(2**(num_stage-1))
        self.head=Head(final_dim,num_class)


    def forward(self,x:torch.Tensor):

        state_list=self.backbone(x)
        last_state=state_list[-1]
        logits=self.head(last_state)
        return logits