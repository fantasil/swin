import torch
from .base import TrainerCallback

class ConfidenceTracker(TrainerCallback):
    def __init__(self):
        self.reset()

    def on_phase_begin(self, context):
        self.reset()

    def on_batch_end(self,context):

        batch=context["batch"]
        labels:torch.Tensor=batch[1]
        result=context["result"]
        logits=result["logits"]
        
        self.update(logits=logits,labels=labels)

    def on_phase_end(self, context):
        if self.total_samples==0:
            raise RuntimeError(f"No sample processed in this epoch")
        phase=context["phase"]
        name=context["name"]
        return self.compute(phase,name)



    def reset(self):
        self.total_confidence = 0.0
        self.correct_confidence = 0.0
        self.wrong_confidence = 0.0

        self.total_samples = 0
        self.correct_samples = 0
        self.wrong_samples = 0

    @torch.no_grad()
    def update(self, logits:torch.Tensor, labels:torch.Tensor):
        probs = torch.softmax(logits, dim=1)
        confidence, preds = probs.max(dim=1)

        correct_mask = preds.eq(labels)
        wrong_mask = ~correct_mask

        self.total_confidence += confidence.sum().item()
        self.correct_confidence += confidence[correct_mask].sum().item()
        self.wrong_confidence += confidence[wrong_mask].sum().item()

        self.total_samples += labels.size(0)
        self.correct_samples += correct_mask.sum().item()
        self.wrong_samples += wrong_mask.sum().item()

    def compute(self,phase:str,name:str):
        return {
            f"{phase}/{name}_mean_confidence": self.total_confidence / self.total_samples,
            f"{phase}/{name}_correct_confidence": (
                self.correct_confidence / self.correct_samples
                if self.correct_samples > 0 else 0.0
            ),
            f"{phase}/{name}_wrong_confidence": (
                self.wrong_confidence / self.wrong_samples
                if self.wrong_samples > 0 else 0.0
            )
        }