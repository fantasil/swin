from backbone import Swin
from data import build_CIFAR10_loader,Cifar10AugentationConfig
from fantasil_backbones.cnn import Cifar10_CNN_Net
from fantasil_backbones.ConvNeXt import ConvNeXt


import torch
import torch.nn as nn
from backbone import TorchResNet18
from model import SwinClassifier,Classifier
from tasks import Classification
from train import Trainer
from fantasil_libs.utils.tools import position_encoding

def main():
    epoches=100
    if torch.cuda.is_available():
        device="cuda"
        batch_size=64
        path=f"d:/projects/checkpoints/_{epoches}.cpkt"
    else:
        device="cpu"
        batch_size=16
        path=f"/data/checkpoints/swin_{epoches}.cpkt"
    
    train_config=Cifar10AugentationConfig(Resize=True,RandomPaddingCrop=True,HorizontalFlip=True,ColorJitter=False,ShiftScaleRotate=False,CoarseDropout=False)
    valid_config=Cifar10AugentationConfig(Resize=True)
    test_config=Cifar10AugentationConfig(Resize=True)
    train_datalader=build_CIFAR10_loader("train",train_config,batch_size,False,True,40,size=None)
    valid_dataloader=build_CIFAR10_loader("train",valid_config,batch_size,False,True,40,size=None)
    test_dataloader=build_CIFAR10_loader("test",test_config,batch_size,False,True,40,size=None)

    
    #model_swin=SwinClassifier(embed_dim=96,in_channel=3,patch_size=2,num_stage=4,num_class=10,window_sizes=[4,4,4,4],shift_sizes=[(2,2),(2,2),(2,2),(2,2)],num_heads=[3,6,12,24],depths=[2,2,6,2],dropout=0.1)
    #model_cnn=Cifar10_CNN_Net()
    #mdoel_convnext=Classifier.from_ConvNeXt(channels=[96,256,384,768],kernel_size=[3,3,3,3],block_depth=[3,3,9,3],patch_kernel_size=2,patch_stride=2,num_class=10)
    #model_reset18=Classifier.from_reset18(embed_dim=512,num_class=10)
    model_swin=Classifier.from_swin(
        embed_dim=96,in_channel=3,patch_size=2,num_stage=4,num_class=10,
        window_sizes=[4,4,4,4],shift_sizes=[(2,2),(2,2),(2,2),(2,2)],num_heads=[3,6,12,24],depths=[2,2,6,2],
        dropout=0.1
    )
    task=Classification(model_swin)

    trainer=Trainer(train_datalader,valid_dataloader,test_dataloader,task,device,epoches=epoches)
    try:
        trainer.fit()
    except Exception as e:
        print(f"[Exception]:{e}")
    #trainer.load(path,"cpu")
    trainer.save(path)
    trainer.fit_test("test",test_dataloader)




main()







#ConvNeXtBlock
    # ├── DepthwiseConv2d
    # ├── LayerNorm
    # ├── Linear(C, 4C)
    # ├── GELU
    # ├── Linear(4C, C)
    # ├── LayerScale
    # └── Residual
