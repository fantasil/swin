from backbone import Swin
from data import build_CIFAR10_loader,Cifar10AugentationConfig
from data.data_provider import build_CIFAR10_loader_from_Torch
from fantasil_backbones.cnn import Cifar10_CNN_Net
from fantasil_backbones.ConvNeXt import ConvNeXt
from fantasil_backbones import Resnet


import torch
import torch.nn as nn
from backbone import TorchResNet18
from model import SwinClassifier,Classifier
from tasks import Classification
from train import Trainer,RawTrainer
from metrics import LossCallback,AccCallback,LearningRateTracker,ConfidenceTracker
from fantasil_libs.utils.tools import position_encoding
from datetime import datetime
from pathlib import Path

def get_module_constant_memory(module:torch.nn.Module):

    params_memory=sum(
        p.numel() * p.element_size()
        for p in module.parameters()
    )

    buffer_memory=sum(
        b.numel()*b.element_size()
        for b in module.buffers()
    )

    return {
        "parameters":params_memory,
        "buffers":buffer_memory,
        "total":params_memory+buffer_memory,
    }

def main():
    epoches=100
    model_name=""
    log_dir=f"./logs/{model_name}"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if torch.cuda.is_available():
        device="cuda"
        batch_size=64
        cpkt_dir=f"d:/projects/checkpints/"
    else:
        device="cpu"
        batch_size=16
        cpkt_dir=f"/data/checkpoints/"
        

    assert Path(cpkt_dir).exists(),f"[BadCpktDir]:{cpkt_dir}"
    assert Path(log_dir).exists(),f"[BadLogDir]:{log_dir}"
    cpkt_path=f"{cpkt_dir}/{model_name}_{epoches}.cpkt"
    log_path=f"{log_dir}/{model_name}/expriment_{now}"


    
    
    # train_config=Cifar10AugentationConfig(Resize=True,RandomPaddingCrop=True,HorizontalFlip=True,ColorJitter=False,ShiftScaleRotate=False,CoarseDropout=False)
    # valid_config=Cifar10AugentationConfig(Resize=True)
    # test_config=Cifar10AugentationConfig(Resize=True)
    # train_dataloader=build_CIFAR10_loader("train",train_config,batch_size,False,True,20,size=None)
    # valid_dataloader=build_CIFAR10_loader("train",valid_config,batch_size,False,True,20,size=None)
    # test_dataloader=build_CIFAR10_loader("test",test_config,batch_size,False,True,40,size=None)

    train_dataloader,valid_dataloader,test_dataloader=build_CIFAR10_loader_from_Torch(batch_size=batch_size,drop_last=True,num_workers=0,train_per_class=20,valid_per_class=20,seed=42)

    
    #model_swin=SwinClassifier(embed_dim=96,in_channel=3,patch_size=2,num_stage=4,num_class=10,window_sizes=[4,4,4,4],shift_sizes=[(2,2),(2,2),(2,2),(2,2)],num_heads=[3,6,12,24],depths=[2,2,6,2],dropout=0.1)
    #model_cnn=Cifar10_CNN_Net()
    #mdoel_convnext=Classifier.from_ConvNeXt(channels=[96,256,384,768],kernel_size=[3,3,3,3],block_depth=[3,3,9,3],patch_kernel_size=2,patch_stride=2,num_class=10)
    #model_reset18=Classifier.from_reset18(embed_dim=512,num_class=10)
    # model_swin=Classifier.from_swin(
    #     embed_dim=64,in_channel=3,patch_size=2,num_stage=3,num_class=10,
    #     window_sizes=[4,4,2],shift_sizes=[(2,2),(2,2),(1,1)],num_heads=[2,4,8],depths=[2,6,2],
    #     dropout=0.1
    # )
    model=Classifier.from_resnet(
        patch_size=2,
        in_channels=3,
        kernel_sizes=[3,3,3],
        embed_dims=[64,128,256,256],
        block_depth=[3,9,6],
        down_strides=[2,2,2],
        use_down_samples=[True,True,False],
        num_class=10
    )
    #model=TorchResNet18()

    task=Classification(model)




    

    trainer=Trainer(train_dataloader,valid_dataloader,test_dataloader,task,device,epoches=epoches,log_dir=log_path)
    trainer=RawTrainer(task=task,device=device,base_lr=2.5e-4,weight_decay=5e-2,log_dir=log_path)
    callbacks=[LossCallback(),AccCallback(),LearningRateTracker(),ConfidenceTracker()]
    trainer.register_callbacks(callbacks=callbacks)

    trainer.train_loop(epoches,train_dataloader,valid_dataloader,max_lr=5e-4,warm_up=10)
    #trainer.fit()
    
    #trainer.load(path,"cpu")
    trainer.save(cpkt_path)
    #trainer.fit_test("test",test_dataloader)




main()







#ConvNeXtBlock
    # ├── DepthwiseConv2d
    # ├── LayerNorm
    # ├── Linear(C, 4C)
    # ├── GELU
    # ├── Linear(4C, C)
    # ├── LayerScale
    # └── Residual
