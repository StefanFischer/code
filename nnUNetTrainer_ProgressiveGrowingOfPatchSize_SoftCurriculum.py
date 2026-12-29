"""
############################## PGPS-curricula comment ##############################
PGPS with soft transitions between patch sizes (_SoftCurriculum). The hard curriculum switches from one patch size
to the next at a stage boundary. Here each batch is drawn at one of two neighbouring patch sizes, and the probability
of the larger one rises linearly from one stage's middle to the next stage's middle:

    stage s spans [start_s, end_s) as in the hard curriculum (start_s = s * E, E = int(num_epochs / num_stages); the
    last stage also takes the remaining epochs), its middle is m_s = (start_s + end_s) / 2.
    t < m_0:                only the first patch size
    m_s <= t < m_(s+1):     patch size s+1 with probability (t - m_s) / (m_(s+1) - m_s), otherwise patch size s
    t >= m_last:            only the final patch size

t is the training time in epochs, advanced per iteration (epoch + iteration / iterations per epoch). At a stage
boundary the two patch sizes are drawn half and half. In expectation every patch size gets E epochs, as in the hard
curriculum. Only when the last stage is longer than E (leftover epochs, length L) the last two shift: the final
patch size gets E/4 + 3L/4 instead of L, the one before it (E + L)/4 + E/2 instead of E (BTCV: 68 and 64 instead of
70 and 62).

The whole batch has one patch size; its batch size is that patch size's batch size (PGPS-Performance: constant voxels
per batch, PGPS-Efficiency: 2). The loaders of both patch sizes are kept alive while they are mixed, so up to two
training augmenters with nnUNet_n_proc_DA workers each run at the same time. The unused one only fills its queue and
then waits, so this costs memory, not CPU.

The draws come from a generator seeded with (soft_curriculum_seed, epoch): all DDP ranks draw the same patch size in
the same iteration, and continued training repeats the draws of a run from scratch.
"""
import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClampFGBBox import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_1Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_10Percent, _finish_augmenter
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent


def _ps_str(patch_size) -> str:
    return 'x'.join(str(int(i)) for i in patch_size)


def soft_curriculum_stage_middles(num_patch_sizes: int, epochs_per_stage: int, num_epochs: int) -> np.ndarray:
    """Middle of every stage in epochs. Stage s starts at s * epochs_per_stage; the last one ends at num_epochs."""
    starts = np.arange(num_patch_sizes, dtype=float) * epochs_per_stage
    ends = np.append(starts[1:], float(num_epochs))
    return (starts + ends) / 2


def soft_curriculum_mix(t: float, middles: np.ndarray):
    """
    (s, p) at training time t (epochs): the batch has patch size s + 1 with probability p, otherwise patch size s.
    p is 0 before the first and after the last stage middle.
    """
    n = len(middles)
    if n == 1 or t < middles[0]:
        return 0, 0.
    if t >= middles[-1]:
        return n - 1, 0.
    s = int(np.searchsorted(middles, t, side='right')) - 1
    return s, float((t - middles[s]) / (middles[s + 1] - middles[s]))


class _SoftCurriculumMixin(object):
    """Replaces the PGPS training loop (module docstring). For the PGPS-Efficiency and -Performance trainers."""
    soft_curriculum_seed = 0

    def _soft_train_loader(self, stage: int):
        """Training augmenter of one patch-size stage, created on first use."""
        loaders = self._soft_loaders
        if stage not in loaders:
            self.patch_size = self.patch_sizes[stage]
            self.batch_size = self.batch_sizes[stage]
            self.configuration_manager.set_patch_size(self.patch_size)
            self.configuration_manager.set_batch_size(self.batch_size)
            self.print_to_log_file('Soft curriculum: loader for stage %d, patch size %s, batch size %d' %
                                   (stage, _ps_str(self.patch_size), self.batch_size))
            loaders[stage], unused_val_loader = self.get_dataloaders()
            _finish_augmenter(unused_val_loader)
        return loaders[stage]

    def _soft_keep_loaders(self, needed):
        for stage in [k for k in self._soft_loaders if k not in needed]:
            _finish_augmenter(self._soft_loaders.pop(stage))

    def _shutdown_dataloaders(self):
        super()._shutdown_dataloaders()
        for stage in list(getattr(self, '_soft_loaders', {})):
            _finish_augmenter(self._soft_loaders.pop(stage))

    def run_training(self):
        self.on_train_start()

        self.print_to_log_file(
            '######################### Progressive Growing of Patchsize Training Config #########################')
        self.print_to_log_file('Original patch size: ' + str(self.configuration_manager.patch_size))
        self.print_to_log_file('Original batch size: ' + str(self.configuration_manager.batch_size))
        num_pool_per_axis = np.sum(np.array(self.configuration_manager.pool_op_kernel_sizes) == 2,
                                   axis=0).tolist()
        self.print_to_log_file('num_pool_per_axis defines smallest processable patch size: ' + str(num_pool_per_axis))
        self.min_patch_size = np.array([2 ** i for i in num_pool_per_axis])
        self.print_to_log_file(
            'Minimal possible patch size and minimal possible patch size increments: ' + str(self.min_patch_size))
        self.num_pool_per_axis = num_pool_per_axis
        self.stage = 0

        self.plan_batch_size()
        self.min_patch_size = self.patch_sizes[0]
        self.print_to_log_file('Minimal USED patch size: ' + str(self.min_patch_size))
        num_stages = self._num_patch_size_stages(num_pool_per_axis)
        self.print_to_log_file('Number of different patchsize phases : ' + str(num_stages))

        epochs_per_stage = int(self.num_epochs / num_stages)
        middles = soft_curriculum_stage_middles(len(self.patch_sizes), epochs_per_stage, self.num_epochs)
        self.print_to_log_file('Soft curriculum: stage middles (epochs) ' + str([round(float(m), 1) for m in middles]) +
                               '; only the first patch size before %.1f, only the final one from %.1f, linear '
                               'mixing of neighbouring patch sizes in between' % (middles[0], middles[-1]))
        self.print_to_log_file(
            '######################### Progressive Growing of Patchsize Training Config #########################')

        # validation always at the final patch size
        self.configuration_manager.set_patch_size(self.original_patch_size)
        self.configuration_manager.set_batch_size(self.original_batch_size)
        self.patch_size, self.batch_size = self.original_patch_size, self.original_batch_size
        _finish_augmenter(getattr(self, 'dataloader_val_max_patch_size', None))
        unused_train_loader, self.dataloader_val_max_patch_size = self.get_dataloaders()
        _finish_augmenter(unused_train_loader)

        self._soft_loaders = {}
        num_iterations = int(self.num_iterations_per_epoch)
        for epoch in range(self.current_epoch, self.num_epochs):
            rng = np.random.default_rng([self.soft_curriculum_seed, epoch])
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = []
            counts = {}
            expected = {}
            for batch_id in range(num_iterations):
                s, p = soft_curriculum_mix(epoch + batch_id / num_iterations, middles)
                expected[s] = expected.get(s, 0.) + 1 - p
                if p > 0:
                    expected[s + 1] = expected.get(s + 1, 0.) + p
                u = rng.random()
                stage = s + 1 if u < p else s
                self._soft_keep_loaders({s, s + 1} if p > 0 else {s})
                loader = self._soft_train_loader(stage)
                self.stage = stage
                self.patch_size = self.patch_sizes[stage]
                self.batch_size = self.batch_sizes[stage]
                self.dataloader_train_cur_patch_size = loader
                counts[stage] = counts.get(stage, 0) + 1
                train_outputs.append(self.train_step(next(loader)))
            self.on_train_epoch_end(train_outputs)
            self.print_to_log_file('Soft curriculum: batches per patch size (drawn / expected) ' +
                                   ', '.join('%s: %d / %.1f' % (_ps_str(self.patch_sizes[k]), counts.get(k, 0),
                                                                 expected[k]) for k in sorted(expected)))

            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val_max_patch_size)))
            self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()

        self._soft_keep_loaders(set())
        self.dataloader_train_cur_patch_size = None
        self.configuration_manager.set_patch_size(self.original_patch_size)
        self.configuration_manager.set_batch_size(self.original_batch_size)
        self.on_train_end()


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_SoftCurriculum(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_SoftCurriculum_10Percent(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_SoftCurriculum_1Percent(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SoftCurriculum(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SoftCurriculum_10Percent(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SoftCurriculum_1Percent(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_SoftCurriculum(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_SoftCurriculum_10Percent(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_SoftCurriculum_1Percent(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_SoftCurriculum(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_SoftCurriculum_1Percent(
        _SoftCurriculumMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_1Percent):
    pass
