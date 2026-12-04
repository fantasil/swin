from fantasil_libs.attentions.attens import StdAttention

import torch
import torch.nn as nn


class QueryPooling(nn.Module):

    def __init__(self, embed_dim,num_head,dropout=0.1,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.atten=StdAttention(embed_dim,num_head,dropout)
        self.query_obj=nn.Parameter(torch.randn([1,1,embed_dim])*0.02) #mean=0,std=0.02的初始分布

        self.norm_q=nn.LayerNorm(embed_dim)
        self.norm_k=nn.LayerNorm(embed_dim)

        self._init_weight()

    def forward(self,state:torch.Tensor)->torch.Tensor:

        B=state.size(0)
        state=state.flatten(1,2) #[B,H*W,C]

        query=self.query_obj.expand(B,-1,-1)

        residual=query

        state=residual+self.atten.forward(
            query=self.norm_q(query),
            key=self.norm_k(state)
        )

        return state.squeeze(1)

    def _init_weight(self,):
        for m in [self.norm_q,self.norm_k]:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)