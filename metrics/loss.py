
import torch
from .base import TrainerCallback
from typing import Dict

class LossCallback(TrainerCallback):
    """
    Loss统计回调
    """
    def __init__(self):
        super().__init__()
        self.total_loss=0.0
        self.total_raw_loss=0.0
        self.total_sample=0

    def on_phase_begin(self, context):
        # 重置数据
        self.reset()


    def on_batch_end(self, context):
        # 提取所需信息
        batch=context["batch"]
        result=context["result"]
        loss:torch.Tensor=result["loss"]
        raw_loss:torch.Tensor=result["raw_loss"]
        imgs:torch.Tensor=batch[0]
        num_sample=imgs.size(0)
        # 更新信息
        self.update(loss=loss,raw_loss=raw_loss,num_sample=num_sample)

    def on_phase_end(self,context):
        # 提取信息
        if self.total_sample==0:
            raise RuntimeError(f"No sample processed in this epoch")
        phase=context["phase"]
        name=context["name"]
        # 计算并返回最终数据
        return self.compute(phase,name)

    def reset(self,)->None:
        self.total_loss=0.0
        self.total_raw_loss=0.0
        self.total_sample=0

    def update(self,loss:torch.Tensor,raw_loss:torch.Tensor,num_sample:int)->None:

        batch_loss=num_sample*loss.item()
        batch_raw_loss=num_sample*raw_loss.item()

        self.total_sample+=num_sample
        self.total_loss+=batch_loss
        self.total_raw_loss+=batch_raw_loss

    def compute(self,phase:str,name:str)->Dict:
        avg_loss=self.total_loss/self.total_sample
        avg_raw_loss=self.total_raw_loss/self.total_sample
        return {
            f"{phase}/{name}_avg_loss":avg_loss,
            f"{phase}/{name}_avg_raw_loss":avg_raw_loss
        }
