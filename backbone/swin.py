import torch
import torch.nn as nn

from stage import Stage
from fantasil_libs.utils.tools import get_2d_position_encoding


class PatchMerging(nn.Module):
    def __init__(self, in_dim:int,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm=nn.LayerNorm(4*in_dim)
        self.proj=nn.Linear(4*in_dim,2*in_dim)
        self._init_weight()
        
    def forward(self,x:torch.Tensor):
        """
        x:[B,H,W,C]
        """
        x0 = x[:, 0::2, 0::2, :]  # Top-Left
        x1 = x[:, 1::2, 0::2, :]  # Bottom-Left
        x2 = x[:, 0::2, 1::2, :]  # Top-Right
        x3 = x[:, 1::2, 1::2, :]  # Bottom-Right
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x=self.proj(self.norm(x))
        return  x

    def _init_weight(self,):
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

        nn.init.trunc_normal_(self.proj.weight,std=0.02)
        nn.init.zeros_(self.proj.bias)


class Swin(nn.Module):

    def __init__(self,embed_dim,
                 in_channel,patch_size,num_stage,
                 window_sizes,
                 shift_sizes,
                 num_heads,
                 depths,
                 dropout=0.1,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.proj=nn.Linear(patch_size**2*in_channel,embed_dim) 
        self.conv=nn.Conv2d(in_channel,out_channels=embed_dim,kernel_size=patch_size,stride=patch_size)
        
        self.merges=nn.ModuleList(
            [
                PatchMerging(embed_dim*2**i) for i in range(num_stage-1) 
            ]
        )
        
        dims=[embed_dim*2**i for i in range(num_stage)]
        self.stages=nn.ModuleList(
            [
                Stage(dims[i],num_heads[i],window_sizes[i],shift_sizes[i],depths[i],dropout) for  i in range(num_stage)
            ]
        )

        #self.register_buffer("relative_position_index",self._build_relative_postion_index(window_size))

        self.patch_size=patch_size
        self._init_weight()

    def forward(self,x:torch.Tensor):
        """
        x:[B,C,H,W]
        """
        # x=self._patch_partition(x)
        # x=self._linear_embedding(x)
        #x=self._add_position_encoding(x)
        x=self._conv_embedding(x)
        x=self.stages[0](x)
        feature_list=[x]
        for merge,stage in zip(self.merges,self.stages[1:]):
            x=merge(x)
            #x=self._add_position_encoding(x)
            x=stage(x)
            feature_list.append(x)
        return feature_list

    def _add_position_encoding(self,x:torch.Tensor):
        _,H,W,C=x.shape
        pos_embed=get_2d_position_encoding(H,W,C,device=x.device).view(1,H,W,C)
        return x+pos_embed



    def _patch_partition(self,x:torch.Tensor):
        """
        x:[B,C,H,W],分块
        """
        B,C,H,W=x.shape
        P=self.patch_size
        assert H%P==0 and W%P==0,f"[PatchPartition]:assert H//P,W//P failed"
        x=x.permute(0,2,3,1).contiguous() #[B,H,W,C]
        x=x.view(B,H//P,P,W//P,P,C).permute(0,1,3,2,4,5).contiguous().view(B,H//P,W//P,(P**2)*C)
        return x  

    def _linear_embedding(self,x:torch.Tensor):
        """
        x:[B,H,W,C],
        """
        return self.proj(x)

    def _conv_embedding(self,x:torch.Tensor):
        """
        x:[B,C,H,W]
        """
        x=self.conv(x)
        x=x.permute(0,2,3,1).contiguous()
        return x


        

    def _init_weight(self,):
        nn.init.trunc_normal_(self.proj.weight,std=0.02)
        nn.init.zeros_(self.proj.bias)

    # def _build_relative_postion_index(self,window_size:int):
    #     """
    #     构造相对位置索引
    #     """
    #     M=window_size
    #     coord_h=torch.arange(M)
    #     coord_w=torch.arange(M)

    #     coord=torch.stack(
    #         torch.meshgrid(coord_h,coord_w,indexing="ij")
    #     ) # [2,M,M] 其中[0,M,M]表达x值，[1,M,M]表达y值，共同表达窗口坐标

    #     coord=coord.flatten(1) #[2,m^2]

    #     relative_coord=(
    #         coord[:,:,None]-coord[:,None,:]
    #     ) #[2,M**2,M**2] 表达所有的相对关系

    #     relative_coord=relative_coord.permute(1,2,0).contiguous()

    #     relative_coord[:,:,0]+=M-1 # delta_x平移
    #     relative_coord[:,:,1]+=M-1 # delta_y平移
    #     relative_coord[:,:,0]*=2*M-1 #加上行偏置
    #     relative_position_index=relative_coord.sum(-1) #求和得到一维索引
    #     return relative_position_index

