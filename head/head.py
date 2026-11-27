

import torch
import torch.nn as nn



class Head(nn.Module):

    def __init__(self,embed_dim,num_class, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.proj=nn.Linear(embed_dim,num_class)
        self._init_weight()

    def forward(self,state:torch.Tensor):

        B,H,W,C=state.shape
        state=torch.mean(state,dim=(1,2))
        return self.proj(state)


    def _init_weight(self,):
        nn.init.trunc_normal_(self.proj.weight,std=0.02)
        nn.init.zeros_(self.proj.bias)

