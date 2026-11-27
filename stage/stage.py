from block import MsaBlock
import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim,num_head,window_size,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.w_msa=MsaBlock(embed_dim,num_head,window_size)
        self.sw_msa=MsaBlock(embed_dim,num_head,window_size)
        self.window_size=window_size
    def forward(self,x,shift_size,valid_mask,atten_mask,relative_position_index):
        x=self.w_msa(x,atten_mask=valid_mask,shift_size=0,relative_position_index=relative_position_index)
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
        

    def forward(self,x:torch.Tensor,valid_mask:torch.Tensor,relative_position_index:torch.Tensor):
        """
        x:[B,H,W,C]
        valid_mask:[B,H,W]
        """
        B,H,W,C=x.shape
        M=self.window_size
        S=M//2
        cyclic_shift_mask=self._build_cyclic_shift_mask(H,W,M,S,device=x.device)
        cyclic_shift_mask=cyclic_shift_mask[None,:,None,:,:].expand(B,-1,-1,-1,-1).reshape(B*(H//M)*(W//M),1,M**2,M**2)
        atten_mask=self._build_atten_mask(valid_mask,cyclic_shift_mask,M)
        for blk in self.blks:
            x=blk(x,S,valid_mask,atten_mask,relative_position_index)
        return x

    def _build_atten_mask(self,valid_mask:torch.Tensor,cyclic_shift_mask:torch.Tensor,window_size:int):
        """
        valid_mask:[B,H,W]
        cyclic_shift_mask:[HW//M**2,M**2,M**2]
        """

        M=window_size

        if valid_mask is not None:
            B,H,W=valid_mask.shape
            assert H%M==0 and W%M==0,f"[CyclicShiftMask]:assert H%M=0 or W%M=0 failed with [H:{H},W:{W},M:{M}]"
            valid_mask=valid_mask.view(B,H//M,M,W//M,M).permute(0,1,3,2,4).contiguous().view(B*H*W//M**2,M**2)
            valid_mask=valid_mask[:,:,None]&valid_mask[:,None,:] #[BHW//M**2,M**2,M**2]
            valid_mask=valid_mask.view(B*H*W//M**2,1,M**2,M**2)
            if cyclic_shift_mask is not None:
                atten_mask=valid_mask&cyclic_shift_mask
            else:
                atten_mask=valid_mask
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

        if S==0:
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

        
        

        pass

    