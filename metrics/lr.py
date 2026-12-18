
import torch
from .base import TrainerCallback

class LearningRateTracker(TrainerCallback):

    def on_epoch_end(self, context):
        trainer=context["trainer"]
        optimizer:torch.optim.Optimizer=trainer.optimizer
        lr=optimizer.param_groups[0]["lr"]
        return {
            f"epoch/lr":lr
        }