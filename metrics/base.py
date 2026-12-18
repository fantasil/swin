
class TrainerCallback:

    def on_batch_begin(self,context):
        pass

    def on_batch_end(self,context):
        pass

    def on_epoch_begin(self,context):
        """
        全局epoch开始
        """
        pass

    def on_epoch_end(self,context):
        """
        全局epoch结束
        """
        pass

    def on_phase_begin(self,context):
        """
        某个dataloader的epoch周期
        """
        pass

    def on_phase_end(self,context):
        """
        某个dataloader的epoch周期
        """
        pass

    def on_trainer_begin(self,context):
        """
        训练开始
        """
        pass

    def on_trainer_end(self,context):
        """
        训练结束
        """
        pass