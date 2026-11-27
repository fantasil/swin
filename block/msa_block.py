from fantasil_libs.attentions import StdAttention
from fantasil_libs.utils.ffn import BaseFeedForward


import torch
import torch.nn as nn


class MsaBlock(nn.Module):
    def __init__(self, embed_dim,num_head,window_size,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_1=nn.LayerNorm(embed_dim)
        self.norm_2=nn.LayerNorm(embed_dim)
        self.atten=StdAttention(embed_dim,num_head)
        self.window_size=window_size
        #self.mlp=BaseFeedForward(embed_dim,4*embed_dim)
        self.mlp=nn.Sequential(
            
            nn.Linear(embed_dim,4*embed_dim),
            nn.GELU(),
            nn.Linear(4*embed_dim,embed_dim)
            
        )
        # blk独立的可学习偏置参数,基于多头的粒度
        self.relative_position_bias_table=nn.Parameter(
            torch.zeros((2*window_size-1)**2,num_head)
        )
        self.window_size=window_size
        self.num_head=num_head

        self._init_weight()


    def forward(self,x:torch.Tensor,atten_mask:torch.Tensor,shift_size:int,relative_position_index:torch.Tensor):
        """
        x:[B,H,W,C]
        """
        B,H,W,C=x.shape
        M=self.window_size
        S=shift_size #shift size
        assert H%M==0 and W%M==0,f"[MsaBlock]:assert H%M==0 or W%M==0 failed with [H:{H},W:{W},M:{M}]"
        assert 0<=shift_size <M,f"[MsaBlock]:bad shift size"

        atten_bias=self._build_relativate_position_bias(relative_position_index)

        window_partition_flag=H>M or W>M 
        cyclic_shift_flag=shift_size>0 and window_partition_flag

        #roll
        if cyclic_shift_flag:
            x=torch.roll(x,(-S,-S),dims=(1,2))
        #window-partition
        if window_partition_flag:
            x=x.view(B,H//M,M,W//M,M,C).permute(0,1,3,2,4,5).contiguous().view(-1,M**2,C)
        else:
            x=x.view(B,-1,C)
        residual=x
        #LN
        x:torch.Tensor=self.norm_1(x)
        #sw_msa
        x=residual+self.atten(x,atten_mask=atten_mask,atten_bias=atten_bias)
        residual=x
        #LN
        x=self.norm_2(x)
        x=residual+self.mlp(x)
        #window-repartition
        if window_partition_flag:
            x=x.view(B,H//M,W//M,M,M,C).permute(0,1,3,2,4,5).contiguous().view(B,H,W,C)
        else:
            x=x.view(B,H,W,C)
        #reverse
        if cyclic_shift_flag:
            x=torch.roll(x,(S,S),dims=(1,2))
        return x

    def _build_relativate_position_bias(self,relative_position_index:torch.Tensor)->torch.Tensor:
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
        for m in [self.norm_1,self.norm_2]:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

        for m in self.mlp:
            if isinstance(m,nn.Linear):
                nn.init.trunc_normal_(m.weight,std=0.02)
                nn.init.zeros_(m.bias)


    def _forward_bk(self,x:torch.Tensor,atten_mask:torch.Tensor,shift_size:int,relative_position_index:torch.Tensor):
        """
        x:[B,H,W,C]
        """
        B,H,W,C=x.shape
        M=self.window_size
        S=shift_size #shift size
        assert H%M==0 and W%M==0,f"[MsaBlock]:assert H%M==0 or W%M==0 failed with [H:{H},W:{W},M:{M}]"
        assert 0<=shift_size <M,f"[MsaBlock]:bad shift size"

        atten_bias=self._build_relativate_position_bias(relative_position_index)

        #roll
        if S>0:
            x=torch.roll(x,(-S,-S),dims=(1,2))
        #window-partition
        x=x.view(B,H//M,M,W//M,M,C).permute(0,1,3,2,4,5).contiguous().view(-1,M**2,C)
        residual=x
        #LN
        x:torch.Tensor=self.norm_1(x)
        #sw_msa
        x=residual+self.atten(x,atten_mask=atten_mask,atten_bias=atten_bias)
        residual=x
        #LN
        x=self.norm_2(x)
        x=residual+self.mlp(x)
        #window-repartition
        x=x.view(B,H//M,W//M,M,M,C).permute(0,1,3,2,4,5).contiguous().view(B,H,W,C)
        #reverse
        if S>0:
            x=torch.roll(x,(S,S),dims=(1,2))
        return x

