from backbone import Swin
from typing import List
from fantasil_backbones.ConvNeXt import ConvNeXt
from fantasil_backbones import Resnet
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
        fts_list=self.backbone(x)
        last_ft=fts_list[-1]
        state=self.pooling(last_ft)
        logits=self.head(state)
        return logits

    @classmethod
    def from_swin(cls,embed_dim,in_channel,patch_size,num_stage,num_class,window_sizes,shift_sizes,num_heads,depths,dropout=0.1):
        backbone=Swin(embed_dim=embed_dim,in_channel=in_channel,patch_size=patch_size,
                           num_stage=num_stage,window_sizes=window_sizes,shift_sizes=shift_sizes,
                           num_heads=num_heads,depths=depths,dropout=dropout)
        final_dim=embed_dim*(2**(num_stage-1))
        
        pooling=MeanPooling(dims=(1,2))
        head=Head(final_dim,num_class)
        return Classifier(backbone=backbone,pooling=pooling,head=head)

    @classmethod
    def from_ConvNeXt(cls,channels,kernel_size,block_depth,patch_kernel_size:int,patch_stride:int,num_class:int):
        backbone=ConvNeXt(channels=channels,kernel_size=kernel_size,block_depth=block_depth,patch_kernel_size=patch_kernel_size,patch_stride=patch_stride)
        final_dim=channels[-1]
        norm=nn.LayerNorm(final_dim)
        pooling=MeanPooling()
        head=Head(final_dim,num_class)
        return Classifier(backbone=backbone,norm=norm,pooling=pooling,head=head)

    @classmethod
    def from_reset18(cls,embed_dim,num_class):
        backbone=TorchResNet18()
        
        pooling=MeanPooling()
        head=Head(embed_dim,num_class)
        return Classifier(backbone=backbone,pooling=pooling,head=head)


    @classmethod
    def from_resnet(cls,patch_size,in_channels,embed_dims,kernel_sizes,block_depth,down_strides,use_down_samples,num_class):

        backbone=Resnet(patch_size,in_channels=in_channels,kernel_sizes=kernel_sizes,
               embed_dims=embed_dims,block_depth=block_depth,
               down_strides=down_strides,use_down_smaples=use_down_samples)

        final_dim=embed_dims[-1]
        pooling=MeanPooling(dims=(2,3))
        head=Head(final_dim,num_class)
        return Classifier(backbone=backbone,pooling=pooling,head=head)
        