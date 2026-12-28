"""
############################## PGPS-curricula comment ##############################
PGPS with one learning-rate schedule per patch-size stage (_StageLR): every stage restarts at the initial learning rate
and decays it with nnU-Net's poly schedule to 0 at the end of the stage, instead of one poly schedule over the whole
run. Each stage then trains like fine-tuning the previous stage's network at the new patch size; weights, momentum
buffers and the optimizer carry over.

Why: with the epoch-based poly schedule the large patches, where the deep stages finally get spatial extent, train at
a learning rate that has mostly decayed (BTCV Efficiency: the last quarter of training, with two thirds of all voxels,
runs at 0.0026 -> 0.0004). With _StageLR every patch size gets the full schedule.

Stages are the PGPS stages: stage s starts at epoch s * E with E = int(num_epochs / num_stages); the last stage also
takes the remaining epochs. Within a stage of length L, at epoch e = start + k:
    lr = initial_lr * (1 - k / L) ** 0.9
The mean of this over a stage is the same as the mean of the global poly schedule over the run (1 / 1.9 of the
initial lr), so the sum of learning rates, and with it the total shrinkage from weight decay, stays as in normal
training.

The scheduler is a function of the epoch only, so continued training resumes the schedule exactly. Before PGPS has
planned its stages (during initialize) it behaves as the global poly schedule.
"""
import numpy as np
import torch
from torch.optim.lr_scheduler import _LRScheduler

from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClampFGBBox import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_1Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent


class StagewisePolyLRScheduler(_LRScheduler):
    """
    Poly schedule restarted at every stage start (module docstring). step(epoch) as nnU-Net's PolyLRScheduler.
    Until set_stage_starts is called there is one stage over max_steps, i.e. the global poly schedule.
    """
    def __init__(self, optimizer, initial_lr: float, max_steps: int, exponent: float = 0.9, current_step: int = None):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.max_steps = max_steps
        self.exponent = exponent
        self.stage_starts = [0]
        self.ctr = 0
        super().__init__(optimizer, current_step if current_step is not None else -1)

    def set_stage_starts(self, stage_starts):
        starts = [int(s) for s in stage_starts]
        if starts[0] != 0 or any(b <= a for a, b in zip(starts[:-1], starts[1:])) or starts[-1] >= self.max_steps:
            raise ValueError(f'stage starts must begin at 0, increase and lie below {self.max_steps}: {starts}')
        self.stage_starts = starts

    def lr_at(self, step: int) -> float:
        s = int(np.searchsorted(self.stage_starts, step, side='right')) - 1
        start = self.stage_starts[s]
        end = self.stage_starts[s + 1] if s + 1 < len(self.stage_starts) else self.max_steps
        return self.initial_lr * max(0., 1 - (step - start) / (end - start)) ** self.exponent

    def step(self, current_step=None):
        if current_step is None or current_step == -1:
            current_step = self.ctr
            self.ctr += 1
        new_lr = self.lr_at(current_step)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr
        self._last_lr = [group['lr'] for group in self.optimizer.param_groups]

    def get_last_lr(self):
        return self._last_lr


class _StageLRMixin(object):
    """Trainer mixin for the PGPS trainers: one poly learning-rate schedule per patch-size stage. Put it first."""

    def configure_optimizers(self):
        optimizer, _ = super().configure_optimizers()
        lr_scheduler = StagewisePolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler

    def _num_patch_size_stages(self, num_pool_per_axis):
        # called by run_training after plan_batch_size, before the first epoch (also when training is continued)
        num_stages = super()._num_patch_size_stages(num_pool_per_axis)
        epochs_per_stage = int(self.num_epochs / num_stages)
        # run_training starts stage s at epoch s * epochs_per_stage and stays in the last stage afterwards
        starts = [s * epochs_per_stage for s in range(len(self.patch_sizes))]
        self.lr_scheduler.set_stage_starts(starts)
        self.print_to_log_file(f'Learning rate: one poly schedule per patch-size stage, restarting at '
                               f'{self.initial_lr} at epochs {starts}')
        return num_stages


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_StageLR(
        _StageLRMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_StageLR_10Percent(
        _StageLRMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_StageLR_1Percent(
        _StageLRMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_StageLR(
        _StageLRMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_StageLR_10Percent(
        _StageLRMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_StageLR_1Percent(
        _StageLRMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_StageLR(
        _StageLRMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_StageLR_1Percent(
        _StageLRMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_1Percent):
    pass
