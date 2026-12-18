
import torch
from .base import TrainerCallback

class AccCallback(TrainerCallback):
    """
    正确率统计回调
    """
    def __init__(self):
        super().__init__()
        self.total_correct=0
        self.total_sample=0

    def on_phase_begin(self, context):
        # 重置数据
        self.reset()

    def on_batch_end(self, context):
        # 提取信息
        batch=context["batch"]
        labels:torch.Tensor=batch[1]
        result=context["result"]
        logits:torch.Tensor=result["logits"]

        self.update(logits,labels)

    def on_phase_end(self, context):
        if self.total_sample==0:
            raise RuntimeError(f"No sample processed in this epoch")
        phase=context["phase"]
        name=context["name"]
        return self.compute(phase,name)

    def reset(self,):
        self.total_correct=0
        self.total_sample=0

    @torch.no_grad()
    def update(self,logits:torch.Tensor,labels:torch.Tensor):
        preds=logits.argmax(dim=-1)
        batch_correct=(preds==labels).sum().item()
        batch_sample=labels.size(0)

        self.total_sample+=batch_sample
        self.total_correct+=batch_correct

    def compute(self,phase,name):
        correct_rate=self.total_correct/self.total_sample
        return {
            f"{phase}/{name}_correct_rate":correct_rate
        }