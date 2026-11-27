from block import MsaBlock
import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim,num_head,window_size,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.w_msa=MsaBlock(embed_dim,num_head,window_size)
        self.sw_msa=MsaBlock(embed_dim,num_head,window_size)
        self.window_size=window_size
    def forward(self,x,shift_size,atten_mask,relative_position_index):
        
        x=self.w_msa(x,atten_mask=atten_mask,shift_size=0,relative_position_index=relative_position_index)
        x=self.sw_msa(x,atten_mask=atten_mask,shift_size=shift_size,relative_position_index=relative_position_index)
        return x

class Stage(nn.Module):

    def __init__(self, embed_dim:int,num_head:int,window_size:int,depth:int,*args, **kwargs):
        super().__init__(*args, **kwargs)
        assert depth%2==0,f"[Stage]:bad depth"
        self.blks=nn.ModuleList([
            TransformerBlock(embed_dim,num_head,window_size) for _ in range(depth//2)
        ])
        self.window_size=window_size
        self.register_buffer("relative_position_index",self._build_relative_postion_index(window_size))
        

    def forward(self,x:torch.Tensor):
        """
        x:[B,H,W,C]
        valid_mask:[B,H,W]
        """
        B,H,W,C=x.shape
        M=self.window_size
        S=M//2
        #将H,W padding到M的整数倍
        x,pad_mask=self._pad(x,self.window_size)
        H_new,W_new=pad_mask.shape
        pad_mask=pad_mask.view(1,H_new,W_new).expand(B,H_new,W_new)
        # 构造cyclic_shift_mask
        cyclic_shift_mask=self._build_cyclic_shift_mask(H_new,W_new,M,S,device=x.device)
        # 转换成合适维度表示
        if cyclic_shift_mask is not None:
            cyclic_shift_mask=cyclic_shift_mask[None,:,None,:,:].expand(B,-1,-1,-1,-1).reshape(B*(H_new//M)*(W_new//M),1,M**2,M**2)
        # 合并mask
        atten_mask=self._build_atten_mask(pad_mask,cyclic_shift_mask,M,S)
        for blk in self.blks:
            x=blk(x,atten_mask=atten_mask,shift_size=S,relative_position_index=self.relative_position_index)

        #裁剪至原本的大小
        x=self._crop(x,H,W)
        return x

    def _build_atten_mask(self,pad_mask:torch.Tensor,cyclic_shift_mask:torch.Tensor,window_size:int,shift_size:int):
        """
        pad_mask:[B,H,W]
        cyclic_shift_mask:[HW//M**2,M**2,M**2]
        """

        M=window_size
        S=shift_size

        if pad_mask is not None:
            B,H,W=pad_mask.shape
            if cyclic_shift_mask is not None:
                pad_mask=torch.roll(pad_mask,shifts=(-S,-S),dims=(1,2))
            assert H%M==0 and W%M==0,f"[CyclicShiftMask]:assert H%M=0 or W%M=0 failed with [H:{H},W:{W},M:{M}]"
            pad_mask=pad_mask.view(B,H//M,M,W//M,M).permute(0,1,3,2,4).contiguous().view(B*H*W//M**2,M**2)
            pad_mask=pad_mask[:,:,None]&pad_mask[:,None,:] #[BHW//M**2,M**2,M**2]
            pad_mask=pad_mask.view(B*H*W//M**2,1,M**2,M**2)
            if cyclic_shift_mask is not None:
                atten_mask=pad_mask&cyclic_shift_mask
            else:
                atten_mask=pad_mask
        else:
            atten_mask=cyclic_shift_mask
        return atten_mask
    
    def _build_cyclic_shift_mask(self,height,width,window_size,shift_size,device):
        """
        构造roll之后的区域
        """

        H,W,M,S=height,width,window_size,shift_size

        assert H%M==0 and W%M==0,f"[CyclicShiftMask]:assert H%M=0 or W%M=0 failed with [H:{H},W:{W},M:{M}]"
        assert 0<=S<M,f"[CyclicShiftMask]:assert 0<=S<M failed with [S:{S},M:{M}]"

        window_partition_flag=H>M or W>M
        cyclic_shift_flag=shift_size>0 and window_partition_flag

        if not cyclic_shift_flag:
            return None

        # 
        canvas=torch.zeros([H,W],dtype=torch.int8,device=device) #[H,W]
        # 手动切分
        canvas[:H-M, :W-M] = 0
        canvas[:H-M, W-M:W-S] = 1
        canvas[:H-M, W-S:] = 2

        canvas[H-M:H-S, :W-M] = 3
        canvas[H-M:H-S, W-M:W-S] = 4
        canvas[H-M:H-S, W-S:] = 5

        canvas[H-S:, :W-M] = 6
        canvas[H-S:, W-M:W-S] = 7
        canvas[H-S:, W-S:] = 8
        # window-partition
        canvas=canvas.view(H//M,M,W//M,M).permute(0,2,1,3).contiguous().view(-1,M**2) #[HW//M**2,M**2]

        mask=(canvas[:,:,None]-canvas[:,None,:])==0 #[HW//M**2,M**2,M**2]

        return mask

    def _build_relative_postion_index(self,window_size:int):
        """
        构造相对位置索引
        """
        M=window_size
        coord_h=torch.arange(M)
        coord_w=torch.arange(M)

        coord=torch.stack(
            torch.meshgrid(coord_h,coord_w,indexing="ij")
        ) # [2,M,M] 其中[0,M,M]表达x值，[1,M,M]表达y值，共同表达窗口坐标

        coord=coord.flatten(1) #[2,m^2]

        relative_coord=(
            coord[:,:,None]-coord[:,None,:]
        ) #[2,M**2,M**2] 表达所有的相对关系

        relative_coord=relative_coord.permute(1,2,0).contiguous()

        relative_coord[:,:,0]+=M-1 # delta_x平移
        relative_coord[:,:,1]+=M-1 # delta_y平移
        relative_coord[:,:,0]*=2*M-1 #加上行偏置
        relative_position_index=relative_coord.sum(-1) #求和得到一维索引
        return relative_position_index


    def _pad(self,x:torch.Tensor,window_size:int):
        _,H,W,_=x.shape
        M=window_size
        H_new=((H+M-1)//M)*M
        W_new=((W+M-1)//M)*M
        pad_h=(-H)%M
        pad_w=(-W)%M
        x_pad=torch.nn.functional.pad(x,(0,0,0,pad_w,0,pad_h))
        valid_mask=torch.ones((H_new,W_new),dtype=torch.bool,device=x.device)
        valid_mask[H:,:]=False
        valid_mask[:,W:]=False
        return x_pad,valid_mask

    def _crop(self,x:torch.Tensor,H:int,W:int):
        return x[:,:H,:W,:]

        
  

    