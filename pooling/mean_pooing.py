import torch
import torch.nn as nn


class MeanPooling(nn.Module):

    def __init__(self, dims=(1,2),*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dims=dims

    def forward(self,x:torch.Tensor):
        """
        x:[B,H,W,C]
        """
        x=x.mean(dim=self.dims)
        return x