from tasks import Classification
from data import build_CIFAR10_loader

import torch
import torch.nn as nn

class Trainer:

    def __init__(self,
                 train_dataloader,
                 valid_dataloader,
                 test_dataloader,
                 task:Classification,
                 device:torch.device,
                 epoches
                 ):
        self.train_dataloader=train_dataloader
        self.valid_dataloader=valid_dataloader
        self.test_dataloader=test_dataloader
        self.task=task.to(device)
        decay_params,no_decay_params=self._build_decay_params()
        self.optimizer=torch.optim.AdamW([
            {"params":decay_params,"weight_decay":1e-4},
            {"params":no_decay_params,"weight_decay":0.0}
        ],lr=1e-4)
        self.scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,T_max=epoches,eta_min=1e-6)
        self.device=device
        self.epoches=epoches
        self.cur_epoch=0

    def _build_decay_params(self,):
        """
        按是否需要支持weight_decay将task的参数拆分成两个列表
        """
        decay_params=[]
        no_decay_params=[]

        for name,param in self.task.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim==1 or name.endswith(".bias"):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        return decay_params,no_decay_params

    def set_epoches(self,epoches:int):
        if self.cur_epoch!=0:
            raise RuntimeError(f"cur_epoch !=0,can't reset epoches")
        self.epoches=epoches
        self.scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,T_max=epoches,eta_min=1e-6)


    def train_step(self,imgs:torch.Tensor,labels:torch.Tensor):

        imgs=imgs.to(self.device)
        labels=labels.to(self.device)

        self.optimizer.zero_grad(set_to_none=True)

        output=self.task(imgs,labels)

        loss:torch.Tensor=output["loss"]
        logits:torch.Tensor=output["logits"]
        
        preds=logits.argmax(dim=-1)
        correct=(preds==labels).sum().item()
        loss.backward()
        self.optimizer.step()
       
        return {
            "loss":loss.detach(),
            "correct":correct,
            "num_sample":labels.size(0)
        }

    @torch.no_grad()
    def eval_step(self,imgs:torch.Tensor,labels:torch.Tensor):
        imgs=imgs.to(self.device)
        labels=labels.to(self.device)

        output=self.task(imgs,labels)

        loss=output["loss"]
        logits:torch.Tensor=output["logits"]

        preds=logits.argmax(dim=-1)
        correct=(preds==labels).sum().item()
        
        return {
            "loss":loss,
            "correct":correct,
            "num_sample":labels.size(0)
        }

        

    def train_loop(self,epoches):
        self.task.train()
        for epoch in range(epoches):
            total_loss=0.0
            for imgs,labels in self.train_dataloader:
                loss=self.train_step(imgs,labels)["loss"]
                total_loss+=loss.item()
            avg_loss=total_loss/len(self.train_dataloader)
            print(f"[TrainLoop]:epoch:{epoch},loss:{avg_loss}")

    def fit(self):
        with open("temp.txt","a",encoding="utf-8") as file:
            while self.cur_epoch<self.epoches:
                self.task.train()
                train_total_loss=0.0
                train_total_correct=0
                train_total_sample=0
                for i,batch in enumerate(self.train_dataloader):
                    imgs,labels=batch["imgs"],batch["labels"]
                    result=self.train_step(imgs,labels)
                    loss:torch.Tensor=result["loss"]
                    correct=result["correct"]
                    num_sample=result["num_sample"]

                    print(f"[Fit][Train]:epoch:{self.cur_epoch},batch:{i},train_loss:{loss.item():.4f},correct:{correct},num_sample:{num_sample}")
                    
                    train_total_loss+=loss.item()
                    train_total_correct+=correct
                    train_total_sample+=num_sample
                train_avg_loss=train_total_loss/len(self.train_dataloader)
                train_correct_rate=train_total_correct/train_total_sample

                self.task.eval()
                eval_total_loss=0.0
                eval_total_correct=0
                eval_total_sample=0
                for i,batch in enumerate(self.valid_dataloader):
                    imgs,labels=batch["imgs"],batch["labels"]
                    result=self.eval_step(imgs,labels)
                    loss=result["loss"]
                    correct=result["correct"]
                    num_sample=result["num_sample"]
                    
                    print(f"[Fit][Valid]:epoch:{self.cur_epoch},batch:{i},eval_loss:{loss.item():.4f},correct:{correct},num_sample:{num_sample}")

                    eval_total_loss+=loss.item()
                    eval_total_correct+=correct
                    eval_total_sample+=num_sample
                eval_avg_loss=eval_total_loss/len(self.valid_dataloader)
                eval_correct_rate=eval_total_correct/eval_total_sample

                
                print(f"[Test]:epoch:{self.cur_epoch},train_avg_loss:{train_avg_loss:.4f},train_correct_rate:{train_correct_rate:.4f}")
                print(f"[Test]:epoch:{self.cur_epoch},eval_avg_loss:{eval_avg_loss:.4f},eval_correct_rate:{eval_correct_rate:.4f}")

                file.write(f"[Test]:epoch:{self.cur_epoch},train_avg_loss:{train_avg_loss:.4f},train_correct_rate:{train_correct_rate:.4f}\n")
                file.write(f"[Test]:epoch:{self.cur_epoch},eval_avg_loss:{eval_avg_loss:.4f},eval_correct_rate:{eval_correct_rate:.4f}\n")
                file.flush()
                self.cur_epoch+=1
                self.scheduler.step()

    @torch.no_grad()
    def fit_test(self,name:str,dataloader):
        """
        使用当前参数在dataloder提供的数据集上进行测试
        """
        self.task.eval()
        total_loss=0.0
        total_correct=0
        total_samples=0
        for i,batch in enumerate(dataloader):
            imgs,labels=batch["imgs"],batch["labels"]
            result=self.eval_step(imgs,labels)

            loss:torch.Tensor=result["loss"]
            correct=result["correct"]
            num_sample=result["num_sample"]

            total_loss+=loss.item()
            total_correct+=correct
            total_samples+=num_sample

            print(f"[FitTest][{name}]:epoch:{self.cur_epoch},batch:{i},loss:{loss.item():.4f},correct:{correct},num_sample:{num_sample}")

        avg_loss=total_loss/len(dataloader)
        correct_rate=total_correct/total_samples
        print(f"[FitTest][{name}]:epoch:{self.cur_epoch},avg_loss:{avg_loss:.4f},correct_rate:{correct_rate:.4f}")
            

    def save(self,path):

        checkpoint={
            "task":self.task.state_dict(),
            "optimizer":self.optimizer.state_dict(),
            "scheduler":self.scheduler.state_dict(),
            "cur_epoch":self.cur_epoch,
            "epoches":self.epoches
        }

        torch.save(checkpoint,path)

    def load(self,path,map_location):
        checkpoint=torch.load(path,map_location=map_location,weights_only=True)
        self.task.load_state_dict(checkpoint["task"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.cur_epoch=checkpoint["cur_epoch"]
        self.epoches=checkpoint["epoches"]


        

        