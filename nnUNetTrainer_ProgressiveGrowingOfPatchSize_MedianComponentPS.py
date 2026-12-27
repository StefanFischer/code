"""
PGPS whose curriculum starts at the median connected-component size of the smallest class instead of at the minimal
patch size.

The start patch is computed from the preprocessed segmentations of the fold's training cases (so it is at the
configuration's target spacing and comparable to the plans' patch size):
  1. connected components (26-connectivity) per class, or per region for region-based datasets. Components smaller
     than `median_component_min_fraction` (10 %) of the largest component of the same class in the same case are
     dropped: they are annotation and resampling fragments (on Prostate 150 one-voxel PZ specks would otherwise make
     the median 1 x 1 x 1). The ignore label is not a class.
  2. the smallest class is the one with the smallest median component volume.
  3. the start patch is the per-axis median bounding-box extent of that class's components, rounded up to a multiple
     of the minimal PGPS patch size and clipped to [minimal patch size, plans patch size].
From there the curriculum grows as usual (start_patch_size of the PGPS trainers).

Examples (3d_fullres, nnUNetPlans): Prostate -> PZ, 12 x 64 x 128; BTCV -> rad, 16 x 64 x 64.

The result is written to <output_folder>/median_component_start_patch.json and read from there when training is
continued, so it is computed once per fold.
"""
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

from nnunetv2.configuration import default_num_processes
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClampFGBBox import \
    _ClampFGBBoxMixin
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent


def _load_seg(path):
    if path.endswith('.b2nd'):
        import blosc2
        seg = blosc2.open(urlpath=path, mode='r')[:]
    elif path.endswith('.npy'):
        seg = np.load(path, mmap_mode='r')
    else:
        seg = np.load(path)['seg']
    seg = np.asarray(seg)
    return seg[0] if seg.ndim == 4 else seg


def _find_seg_file(folder, case):
    for suffix in ('_seg.b2nd', '_seg.npy', '.npz'):
        p = os.path.join(folder, case + suffix)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f'no preprocessed segmentation for case {case} in {folder}')


def case_components(args):
    """
    Components of every class of one case: {class name: [(volume, (extent per axis)), ...]}.
    Each class is labelled only inside its bounding box, which keeps datasets with many classes affordable.
    """
    path, regions, min_fraction = args
    seg = _load_seg(path)
    structure = ndimage.generate_binary_structure(seg.ndim, 3)
    max_label = int(seg.max())
    label_boxes = ndimage.find_objects(np.clip(seg, 0, None).astype(np.int32), max_label=max_label) if max_label > 0 \
        else []
    out = {}
    for name, values in regions.items():
        boxes = [label_boxes[v - 1] for v in values if 0 < v <= len(label_boxes) and label_boxes[v - 1] is not None]
        if not boxes:
            continue
        box = tuple(slice(min(b[a].start for b in boxes), max(b[a].stop for b in boxes)) for a in range(seg.ndim))
        lab, n = ndimage.label(np.isin(seg[box], values), structure=structure)
        if n == 0:
            continue
        volumes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        keep = volumes >= min_fraction * volumes.max()
        out[name] = [(int(volumes[i]), tuple(s.stop - s.start for s in sl))
                     for i, sl in enumerate(ndimage.find_objects(lab)) if keep[i]]
    return out


def median_component_start_patch(seg_files, regions, min_patch_size, max_patch_size, min_fraction=0.1,
                                 num_processes=default_num_processes):
    """Returns (start patch size, name of the smallest class, per-class summary). See the module docstring."""
    comps = {name: [] for name in regions}
    jobs = [(f, regions, min_fraction) for f in seg_files]
    with Pool(max(1, min(num_processes, len(jobs)))) as pool:
        for case_out in pool.imap_unordered(case_components, jobs, chunksize=1):
            for name, c in case_out.items():
                comps[name].extend(c)
    summary = {}
    for name, c in comps.items():
        if not c:
            continue
        summary[name] = {'n_components': len(c),
                         'median_volume_vox': float(np.median([v for v, _ in c])),
                         'median_extent_vox': np.median(np.array([e for _, e in c]), axis=0).tolist()}
    if not summary:
        raise RuntimeError('no foreground components found in the training cases')
    smallest = min(summary, key=lambda k: summary[k]['median_volume_vox'])
    med = np.array(summary[smallest]['median_extent_vox'])
    min_ps, max_ps = np.array(min_patch_size, dtype=int), np.array(max_patch_size, dtype=int)
    start = np.clip(np.ceil(med / min_ps).astype(int) * min_ps, min_ps, max_ps)
    return [int(i) for i in start], smallest, summary


class _MedianComponentStartMixin(object):
    """
    Trainer mixin for the PGPS trainers: start_patch_size = median component size of the smallest class (module
    docstring). Put it before the PGPS trainer.
    """
    median_component_min_fraction = 0.1
    median_component_cache_file = 'median_component_start_patch.json'

    def _class_regions(self):
        regions = {}
        for name, value in self.dataset_json['labels'].items():
            values = [int(v) for v in (value if isinstance(value, (list, tuple)) else [value])]
            if name == 'ignore' or values == [0]:
                continue
            regions[name] = values
        return regions

    def _compute_median_component_start(self):
        cache = os.path.join(self.output_folder, self.median_component_cache_file)
        if os.path.isfile(cache):
            with open(cache) as f:
                res = json.load(f)
            if res.get('min_fraction') == self.median_component_min_fraction:
                self.print_to_log_file(f'Median component start patch read from {cache}')
                return res
        tr_keys, _ = self.do_split()
        seg_files = [_find_seg_file(self.preprocessed_dataset_folder, k) for k in tr_keys]
        start, smallest, summary = median_component_start_patch(
            seg_files, self._class_regions(), self.min_patch_size, self.original_patch_size,
            self.median_component_min_fraction)
        res = {'start_patch_size': start, 'smallest_class': smallest, 'min_fraction': self.median_component_min_fraction,
               'num_training_cases': len(tr_keys), 'classes': summary}
        if self.global_rank == 0:
            tmp = cache + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(res, f, indent=2)
            os.replace(tmp, cache)
        return res

    def plan_batch_size(self):
        if self.start_patch_size is None:
            res = self._compute_median_component_start()
            self.print_to_log_file('Median component extent per class (training cases, components below '
                                   f'{res["min_fraction"]:g} x the largest of their class and case dropped):')
            for name, s in sorted(res['classes'].items(), key=lambda kv: kv[1]['median_volume_vox']):
                self.print_to_log_file(f'  {name:<24s} components {s["n_components"]:6d}  median volume '
                                       f'{s["median_volume_vox"]:12.0f}  median extent '
                                       f'{"x".join(f"{e:g}" for e in s["median_extent_vox"])}')
            self.print_to_log_file(f'Smallest class: {res["smallest_class"]} -> start patch size '
                                   f'{res["start_patch_size"]}')
            # instance attribute: the class attribute of the parent trainers stays None
            self.start_patch_size = tuple(res['start_patch_size'])
        super().plan_batch_size()


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_MedianComponentPS(
        _MedianComponentStartMixin, _ClampFGBBoxMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Split-crop PGPS (Performance), foreground patches clamped, curriculum starts at the median component size of
    the smallest class (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_MedianComponentPS_10Percent(
        _MedianComponentStartMixin, _ClampFGBBoxMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_MedianComponentPS_1Percent(
        _MedianComponentStartMixin, _ClampFGBBoxMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    pass
