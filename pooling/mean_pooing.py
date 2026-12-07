import torch
import torch.nn as nn


class MeanPooling(nn.Module):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self,x:torch.Tensor):
        """
        x:[B,H,W,C]
        """
        x=x.mean(dim=(1,2))
        return x