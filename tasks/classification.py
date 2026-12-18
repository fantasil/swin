from model import SwinClassifier
import torch
import torch.nn as nn

class Classification(nn.Module):

    def __init__(self, model:SwinClassifier,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model=model
        self.criterion=nn.CrossEntropyLoss(label_smoothing=0.1)
        self.raw_criterion=nn.CrossEntropyLoss()

    def forward(self,imgs:torch.Tensor,labels:torch.Tensor):

        logits=self.model(imgs)
        loss=self.criterion(logits,labels)
        raw_loss=self.raw_criterion(logits,labels)
        return {
            "logits":logits,
            "loss":loss,
            "raw_loss":raw_loss
        }