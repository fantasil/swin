import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from typing import Dict
from math import pi,sin

class RawTrainer:
    def __init__(self,task:nn.Module,device:torch.device,base_lr:float,weight_decay:float,log_dir:str):
        self.device=device
        self.task=task.to(device)
        decay_params,no_decay_params=self._build_decay_params()
        self.optimizer=torch.optim.AdamW(
            [
                {"params":decay_params,"weight_decay":weight_decay},
                {"params":no_decay_params,"weight_decay":0.0}
            ],lr=base_lr
        )
        self.scheduler_warm_up=None
        self.scheduler=None
        self.writer=SummaryWriter(log_dir=log_dir,flush_secs=10)
        self.cur_epoch=0
        self.callbacks=[]
        self.base_lr=base_lr
        

        

    def register_callbacks(self,callbacks):
        self.callbacks.extend(callbacks)
        
    def _call_callbacks(self,hook_name,context):
        outputs={}
        for callback in self.callbacks:
            # 遍历callback通过反射找到hook_name的函数
            func=getattr(callback,hook_name,None)

            if not callable(func):
                continue

            
            result:Dict=func(context)

            if result:
                overlap=outputs.keys()&result.keys()
                if overlap:
                    raise KeyError(f"Duplicate Metrics:{overlap}")
                outputs.update(result)
        return outputs
    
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

    def train_step(self,imgs:torch.Tensor,labels:torch.Tensor):
        self.optimizer.zero_grad(set_to_none=True)

        result=self.task(imgs,labels)

        loss:torch.Tensor=result["loss"]
        raw_loss:torch.Tensor=result["raw_loss"]
        logits:torch.Tensor=result["logits"]

        loss.backward()
        self.optimizer.step()

        return {
            
                "loss":loss.detach(),
                "raw_loss":raw_loss.detach(),
                "logits":logits.detach()
        
        }

    @torch.no_grad()
    def eval_step(self,imgs:torch.Tensor,labels:torch.Tensor):
        result=self.task(imgs,labels)

        loss:torch.Tensor=result["loss"]
        raw_loss:torch.Tensor=result["raw_loss"]
        logits:torch.Tensor=result["logits"]


        return {
            
                "loss":loss.detach(),
                "raw_loss":raw_loss.detach(),
                "logits":logits.detach()
            
        }

    def phase_step(self,epoch,dataloader,dataloader_name,phase,step_func):
        phase_context={"trainer":self,"epoch_idx":epoch,"phase":phase,"name":dataloader_name}
        outputs_begin=self._call_callbacks(hook_name="on_phase_begin",context=phase_context)
        for batch_idx,(imgs,labels) in enumerate(dataloader):
            imgs,labels=imgs.to(self.device),labels.to(self.device)
            batch=(imgs,labels)
            batch_context={
                "trainer":self,
                "phase":phase,
                "epoch_idx":epoch,
                "batch_idx":batch_idx,
                "batch":batch,
                "result":None
            }
            self._call_callbacks(hook_name="on_batch_begin",context=batch_context)
            result=step_func(imgs,labels)
            batch_context["result"]=result
            self._call_callbacks(hook_name="on_batch_end",context=batch_context)
        outputs_end=self._call_callbacks(hook_name="on_phase_end",context=phase_context)

        for key,value in outputs_end.items():
            self.writer.add_scalar(f"{key}",value,global_step=epoch)


   
    def epoch_step(self,epoch,train_dataloader,valid_dataloader):
        epoch_context={"trainer":self,"epoch_idx":epoch}
        output_begin=self._call_callbacks(hook_name="on_epoch_begin",context=epoch_context)
        self.task.train()
        self.phase_step(epoch,train_dataloader,"trainset","train",self.train_step)
        self.task.eval()
        self.phase_step(epoch,valid_dataloader,"evalset","eval",self.eval_step)
        self.phase_step(epoch,train_dataloader,"trainset","eval",self.eval_step)
        outputs_end=self._call_callbacks(hook_name="on_epoch_end",context=epoch_context)

        lr=self.optimizer.param_groups[0]["lr"]
        print(f"[Epoch]:epoch:{epoch},lr:{lr:.6f}")
        for key,value in outputs_end.items():
            self.writer.add_scalar(f"{key}",value,global_step=epoch)




    def train_loop(self,epochs,train_dataloader,valid_dataloader,max_lr,warm_up=0):
        self.max_lr=max_lr
        trainer_context={"trainer":self}
        output_begin=self._call_callbacks(hook_name="on_trainer_begin",context=trainer_context)
        if self.scheduler is None:
            self.scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,T_max=epochs-warm_up,eta_min=1e-5)
        if warm_up!=0:
            self.scheduler_warm_up=self._sine_cycle_warm_lr(warm_up)
            first_lr=next(self.scheduler_warm_up)
            for params_group in self.optimizer.param_groups:
                params_group["lr"]=first_lr

        for epoch in range(self.cur_epoch,epochs):
            self.epoch_step(epoch,train_dataloader=train_dataloader,valid_dataloader=valid_dataloader)
            self._scheduler_step(epoch,warm_up)
            self.cur_epoch=epoch+1
        output_end=self._call_callbacks(hook_name="on_trainer_end",context=trainer_context)
        

    
    def _sine_cycle_warm_lr(self,warm_up_epochs:int):
        """
        """
        for epoch in range(warm_up_epochs+1):
            ratio=sin(pi*epoch/(2*warm_up_epochs))
            cur_lr=self.base_lr+(self.max_lr-self.base_lr)*ratio
            yield cur_lr

    def _scheduler_step(self,epoch,warm_up_epochs):
       
        if epoch<warm_up_epochs:
            cur_lr=next(self.scheduler_warm_up)
            for param_group in self.optimizer.param_groups:
                param_group["lr"]=cur_lr
        else:
            self.scheduler.step()



    def save(self,path):
        cpkt={
            "task":self.task.state_dict(),
            "optimizer":self.optimizer.state_dict(),
            "scheduler":self.scheduler.state_dict(),
            "cur_epoch":self.cur_epoch,
        }
        torch.save(cpkt,path)

    def load(self,path,map_location):

        cpkt=torch.load(path,map_location=map_location,weights_only=True)
        self.task.load_state_dict(cpkt["task"])
        self.optimizer.load_state_dict(cpkt["optimizer"])
        self.scheduler.load_state_dict(cpkt["scheduler"])
        self.cur_epoch=cpkt["cur_epoch"]
       
        
            



    