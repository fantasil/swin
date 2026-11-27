from tasks import Classification
from data import build_CIFAR10_loader

import torch
import torch.nn as nn

class Trainer:

    def __init__(self,
                 train_dataloader,
                 valid_dataloader,
                 task:Classification,
                 device:torch.device
                 ):
        self.train_dataloader=train_dataloader
        self.valid_dataloader=valid_dataloader
        self.task=task.to(device)
        self.optimizer=torch.optim.AdamW(self.task.parameters(),lr=1e-4)
        self.device=device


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
        return {
            "loss":loss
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

    def fit(self,epoches):
        with open("temp.txt","a",encoding="utf-8") as file:
            for epoch in range(epoches):
                self.task.train()
                train_total_loss=0.0
                train_total_correct=0
                train_total_sample=0
                for i,batch in enumerate(self.train_dataloader):
                    imgs,labels=batch["imgs"],batch["labels"]
                    result=self.train_step(imgs,labels)
                    loss=result["loss"]
                    correct=result["correct"]
                    num_sample=result["num_sample"]
                    print(f"[Fit]:epoch:{epoch},batch:{i},train_loss:{loss.item():.4f},correct:{correct},num_sample:{num_sample}")
                    
                    train_total_loss+=loss.item()
                    train_total_correct+=correct
                    train_total_sample+=num_sample
                train_avg_loss=train_total_loss/len(self.train_dataloader)
                train_correct_rate=train_total_correct/train_total_sample

                # self.task.eval()
                # eval_total_loss=0.0
                # for i,batch in enumerate(self.valid_dataloader):
                #     imgs,labels=batch["imgs"],batch["labels"]
                #     loss=self.eval_step(imgs,labels)["loss"]
                #     print(f"[Fit]:epoch:{epoch},batch:{i},eval_loss:{loss.item():.4f}")
                #     eval_total_loss+=loss.item()

                # eval_avg_loss=eval_total_loss/len(self.valid_dataloader)
                #print(f"[Test]:epoch:{epoch},train_avg_loss:{train_avg_loss:.4f},eval_avg_loss:{eval_avg_loss:.4f}")
                print(f"[Test]:epoch:{epoch},train_avg_loss:{train_avg_loss:.4f},train_correct_rate:{train_correct_rate}")
                #file.write(f"[Test]:epoch:{epoch},train_avg_loss:{train_avg_loss:.4f},eval_avg_loss:{eval_avg_loss:.4f}")
                file.write(f"[Test]:epoch:{epoch},train_avg_loss:{train_avg_loss:.4f},train_correct_rate:{train_correct_rate}\n")

        

        