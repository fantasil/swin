import timm
import torch 
import torch.nn as nn


class TorchResNet18(nn.Module):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = timm.create_model("hf_hub:SamAdamDay/resnet18_cifar10", pretrained=False,num_classes=0,global_pool="")
        print(f"[ResNet18]:model:{self.model}")


    def forward(self,x:torch.Tensor):
        fts:torch.Tensor=self.model(x)
        fts=fts.permute(0,2,3,1).contiguous()
        return [fts]