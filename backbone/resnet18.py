import timm
import torch 
import torch.nn as nn


class TorchResNet18(nn.Module):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = timm.create_model("hf_hub:SamAdamDay/resnet18_cifar10", pretrained=False)
        print(f"[ResNet18]:model:{self.model}")


    def forward(self,x:torch.Tensor):
        logits:torch.Tensor=self.model(x)
        
        return logits