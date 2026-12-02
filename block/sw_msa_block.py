from fantasil_libs.utils import AttentionResidualBlock,BaseFeedForward

import torch
import torch.nn as nn


class SWMsaBlock(nn.Module):

    def __init__(self, embed_dim,num_head,hidden_dim,window_size,shift_size,dropout=0.1,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.atten_blk=AttentionResidualBlock(embed_dim,num_head,dropout)
        self.ffn_blk=BaseFeedForward(embed_dim,hidden_dim,dropout)
        self.relative_position_bias_table=nn.Parameter(
            torch.zeros((2*window_size-1)**2,num_head)
        )
        self.window_size=window_size
        self.shift_size=shift_size
        self.num_head=num_head
        self._init_weight()

    def forward(self,x:torch.Tensor,atten_mask:torch.Tensor,relative_position_index:torch.Tensor):
        B,H,W,C=x.shape
        x=self._preprocess(x)
        atten_bias=self._build_relative_position_bias(relative_position_index)
        x=self.atten_blk(x,atten_mask=atten_mask,atten_bias=atten_bias)
        x=self.ffn_blk(x)
        x=self._postprocess(x,B,H,W,C)
        return x        


    def _preprocess(self,x:torch.Tensor):
        """
        roll
        window-partition
        """
        B,H,W,C=x.shape
        M=self.window_size
        SH,SW=self.shift_size
        x=torch.roll(x,(-SH,-SW),dims=(1,2))
        x=x.view(B,H//M,M,W//M,M,C).permute(0,1,3,2,4,5).contiguous().view(-1,M**2,C)
        return x

    def _postprocess(self,x:torch.Tensor,B,H,W,C):
        """
        window-reparition
        re-roll
        """
        M=self.window_size
        SH,SW=self.shift_size
        x=x.view(B,H//M,W//M,M,M,C).permute(0,1,3,2,4,5).contiguous().view(B,H,W,C)
        x=torch.roll(x,(SH,SW),dims=(1,2))
        return x

    def _build_relative_position_bias(self,relative_position_index:torch.Tensor)->torch.Tensor:
        """
        relative_position_index:[M^2,M^2]
        """
        M=self.window_size
        H=self.num_head
        bias=self.relative_position_bias_table[
            relative_position_index
        ] #[M^2,M^2,H]
        bias=bias.view(M**2,M**2,H).permute(2,0,1).contiguous() #[H,M^2,M^2]
        return bias

    def _init_weight(self,):
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)