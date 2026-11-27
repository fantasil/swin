from backbone import Swin
from data import build_CIFAR10_loader

import torch
import torch.nn as nn
from model import SwinClassifier
from tasks import Classification
from train import Trainer



def main():

    device="cuda" if torch.cuda.is_available() else "cpu"
    train_datalader=build_CIFAR10_loader("train",16,False,True,40,size=None)
    
    model=SwinClassifier(embed_dim=96,window_size=7,in_channel=3,patch_size=4,num_stage=4,num_class=10)
    task=Classification(model)

    trainer=Trainer(train_datalader,train_datalader,task,device)

    trainer.fit(50)


from block import MsaBlock
def mas_block_test():

    embed_dim,num_head,window_size=128,8,7
    blk=MsaBlock(embed_dim,num_head,window_size)
    x=torch.rand([16,56,56,128])
    x_out=blk.forward(x,None,shift_size=0)
    print(f"x_out shape:{x_out.shape}")

main()
