from backbone import Swin
from typing import List
from fantasil_backbones.ConvNeXt import ConvNeXt
from pooling import QueryPooling,MeanPooling
from head import Head
from backbone import TorchResNet18

import torch
import torch.nn as nn



class Classifier(nn.Module):

    def __init__(self,backbone,pooling,head,*args, **kwargs):
        super().__init__(*args, **kwargs)

        self.backbone=backbone
        self.pooling=pooling
        self.head=head

    def forward(self,x:torch.Tensor):

        state_list=self.backbone(x)
        last_state=state_list[-1]
        state=self.pooling(last_state)
        logits=self.head(state)
        return logits


    @classmethod
    def from_swin(cls,embed_dim,in_channel,patch_size,num_stage,num_class,window_sizes,shift_sizes,num_heads,depths,dropout=0.1):
        backbone=Swin(embed_dim=embed_dim,in_channel=in_channel,patch_size=patch_size,
                           num_stage=num_stage,window_sizes=window_sizes,shift_sizes=shift_sizes,
                           num_heads=num_heads,depths=depths,dropout=dropout)
        final_dim=embed_dim*(2**(num_stage-1))
        #pooling=QueryPooling(final_dim,num_heads[-1],dropout)
        pooling=MeanPooling()
        head=Head(final_dim,num_class)
        return Classifier(backbone,pooling,head)

    @classmethod
    def from_ConvNeXt(cls,channels,kernel_size,block_depth,patch_kernel_size:int,patch_stride:int,num_class:int):
        backbone=ConvNeXt(channels=channels,kernel_size=kernel_size,block_depth=block_depth,patch_kernel_size=patch_kernel_size,patch_stride=patch_stride)
        final_dim=channels[-1]
        pooling=MeanPooling()
        head=Head(final_dim,num_class)
        return Classifier(backbone,pooling,head)

    @classmethod
    def from_reset18(cls,embed_dim,num_class):
        backbone=TorchResNet18()
        pooling=MeanPooling()
        head=Head(embed_dim,num_class)
        return Classifier(backbone,pooling,head)

        