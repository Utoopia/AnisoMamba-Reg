"""
Data generators for ACDC cardiac registration (ED and ES pairs).

Derived from the VoxelMorph generators (https://github.com/voxelmorph/voxelmorph, Apache License 2.0,
Copyright 2020 Adrian V. Dalca, as stated in the VoxelMorph script headers) as modified in MambaMorph
(https://github.com/Guo-Stone/MambaMorph, MIT License, Copyright (c) 2024 Guo-Stone).
Modified by Min Sung Lee (2026): kept only the generators used in the paper; volume I/O now uses voxelmorph.py.utils
of the installed voxelmorph package instead of the bundled copy.

minmax_norm comes from utils.py of MambaMorph (MIT License, Copyright (c) 2024 Guo-Stone), which builds on VoxelMorph
(Apache License 2.0, Copyright 2020 Adrian V. Dalca); it was moved here when the other functions of utils.py were removed.
"""

import os
import numpy as np
from voxelmorph import py


def minmax_norm(x, axis=None):
    """
    Min-max normalize array using a safe division.

    Arguments:
        x: Array to be normalized.
        axis: Dimensions to reduce during normalization. If None, all axes will be considered,
            treating the input as a single image. To normalize batches or features independently,
            exclude the respective dimensions.

    Returns:
        Normalized array.
    """
    x_min = np.min(x, axis=axis, keepdims=True)
    x_max = np.max(x, axis=axis, keepdims=True)
    return np.divide(x - x_min, x_max - x_min, out=np.zeros_like(x - x_min), where=x_max != x_min)


def split_seg_global(seg, labels, downsize=1):
    # the input label may be discrete
    full_classes = np.max(labels) + 1
    valid_mask = np.isin(np.arange(full_classes), labels)
    shape = seg.shape[:-1]
    one_hot_seg = np.eye(full_classes)[seg.astype(int).reshape(-1)].reshape(*shape, -1)
    return one_hot_seg[:, ::downsize, ::downsize, ::downsize, valid_mask]


def volgen_cardiac(
    subjects,
    vol_path,
    seg_path,
    labels,
    batch_size=1,
    resize_factor=1,
    downsize=1,
):
    """
    Cardiac ES to ED registration generator.
    Yields the ES (source) and ED (target) pair of one subject.

    yields:
        vols: [src_vols, tgt_vols]  each (batch, H, W, D, 1)
        segs: [src_segs, tgt_segs]  each one-hot (batch, H, W, D, n_labels)
    """
    load_params = dict(
        np_var="vol",
        add_batch_axis=True,
        add_feat_axis=True,
        resize_factor=resize_factor,
    )
    while True:
        perm = np.random.permutation(len(subjects))
        for start in range(0, len(subjects), batch_size):
            batch = [
                subjects[perm[i]] for i in range(start, min(start + batch_size, len(subjects)))
            ]

            src_vols_list, tgt_vols_list = [], []
            src_segs_list, tgt_segs_list = [], []

            for pid in batch:
                ed_vol = minmax_norm(
                    py.utils.load_volfile(os.path.join(vol_path, f"{pid}_ED.nii.gz"), **load_params)
                )
                es_vol = minmax_norm(
                    py.utils.load_volfile(os.path.join(vol_path, f"{pid}_ES.nii.gz"), **load_params)
                )
                src_vols_list.append(es_vol)  # ES = source (moving)
                tgt_vols_list.append(ed_vol)  # ED = target (fixed)

                # segs (load as float, then cast)
                seg_params = dict(load_params, np_var="seg")
                ed_seg = py.utils.load_volfile(
                    os.path.join(seg_path, f"{pid}_ED.nii.gz"), **seg_params
                )
                es_seg = py.utils.load_volfile(
                    os.path.join(seg_path, f"{pid}_ES.nii.gz"), **seg_params
                )
                src_segs_list.append(es_seg)
                tgt_segs_list.append(ed_seg)

            src_vols = np.concatenate(src_vols_list, axis=0)
            tgt_vols = np.concatenate(tgt_vols_list, axis=0)
            src_segs = split_seg_global(
                np.concatenate(src_segs_list, axis=0), labels=labels, downsize=downsize
            )
            tgt_segs = split_seg_global(
                np.concatenate(tgt_segs_list, axis=0), labels=labels, downsize=downsize
            )

            yield [src_vols, tgt_vols], [src_segs, tgt_segs]


def volgen_cardiac_both(
    subjects,
    vol_path,
    seg_path,
    labels,
    batch_size=1,
    resize_factor=1,
    downsize=1,
):
    """
    Both-direction cardiac generator.
    Both pairs of every subject (ES to ED and ED to ES) are used for training,
    i.e. N subjects give 2N training pairs; the 2N pairs are shuffled in every epoch.
    """
    load_params = dict(
        np_var="vol",
        add_batch_axis=True,
        add_feat_axis=True,
        resize_factor=resize_factor,
    )
    seg_params = dict(load_params, np_var="seg")

    all_pairs = [(pid, True) for pid in subjects] + [(pid, False) for pid in subjects]

    while True:
        perm = np.random.permutation(len(all_pairs))
        for start in range(0, len(all_pairs), batch_size):
            idxs = [perm[i] for i in range(start, min(start + batch_size, len(all_pairs)))]
            batch = [all_pairs[i] for i in idxs]

            src_vols_list, tgt_vols_list = [], []
            src_segs_list, tgt_segs_list = [], []

            for pid, forward in batch:
                ed_vol = minmax_norm(
                    py.utils.load_volfile(os.path.join(vol_path, f"{pid}_ED.nii.gz"), **load_params)
                )
                es_vol = minmax_norm(
                    py.utils.load_volfile(os.path.join(vol_path, f"{pid}_ES.nii.gz"), **load_params)
                )
                ed_seg = py.utils.load_volfile(
                    os.path.join(seg_path, f"{pid}_ED.nii.gz"), **seg_params
                )
                es_seg = py.utils.load_volfile(
                    os.path.join(seg_path, f"{pid}_ES.nii.gz"), **seg_params
                )

                if forward:  # ES to ED
                    src_vols_list.append(es_vol)
                    tgt_vols_list.append(ed_vol)
                    src_segs_list.append(es_seg)
                    tgt_segs_list.append(ed_seg)
                else:  # ED to ES
                    src_vols_list.append(ed_vol)
                    tgt_vols_list.append(es_vol)
                    src_segs_list.append(ed_seg)
                    tgt_segs_list.append(es_seg)

            src_vols = np.concatenate(src_vols_list, axis=0)
            tgt_vols = np.concatenate(tgt_vols_list, axis=0)
            src_segs = split_seg_global(
                np.concatenate(src_segs_list, axis=0), labels=labels, downsize=downsize
            )
            tgt_segs = split_seg_global(
                np.concatenate(tgt_segs_list, axis=0), labels=labels, downsize=downsize
            )

            directions = [fwd for _, fwd in batch]  # True: ES to ED, False: ED to ES
            yield [src_vols, tgt_vols], [src_segs, tgt_segs], directions
