from backbone import Swin
from data import build_CIFAR10_loader,Cifar10AugentationConfig

import torch
import torch.nn as nn
from model import SwinClassifier
from tasks import Classification
from train import Trainer
from fantasil_libs.utils.tools import position_encoding



def main():
    epoches=100
    device="cuda" if torch.cuda.is_available() else "cpu"

    train_config=Cifar10AugentationConfig(RandomCrop=True,HorizontalFlip=True,ColorJitter=True,ShiftScaleRotate=True,CoarseDropout=False)
    valid_config=Cifar10AugentationConfig()
    test_config=Cifar10AugentationConfig()
    train_datalader=build_CIFAR10_loader("train",train_config,16,False,True,40,size=None)
    valid_dataloader=build_CIFAR10_loader("train",valid_config,16,False,True,40,size=None)
    test_dataloader=build_CIFAR10_loader("test",test_config,16,False,True,40,size=None)

    model=SwinClassifier(embed_dim=96,in_channel=3,patch_size=2,num_stage=4,num_class=10,window_sizes=[7,4,2,2],shift_sizes=[(3,3),(2,2),(1,1),(1,1)],num_heads=[3,6,12,24],depths=[2,2,6,2],dropout=0.1)
    task=Classification(model)

    trainer=Trainer(train_datalader,valid_dataloader,test_dataloader,task,device,epoches=epoches)
    trainer.fit()
    path=f"/data/checkpoints/swin_{epoches}.cpkt"
    #trainer.load(path,"cpu")
    trainer.save(path)
    trainer.fit_test("test",test_dataloader)

main()
