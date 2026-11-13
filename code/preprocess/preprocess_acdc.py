#!/usr/bin/env python3
"""
ACDC preprocessing to 1.8 x 1.8 x 10 mm, 128 x 128 x 16 (ACDC_preprocessed_sitk).

Modified by Min Sung Lee (2026): command-line interface and full-dataset mode added to the reverse-engineered script.
"""

import os
import argparse
import numpy as np
import SimpleITK as sitk
import nibabel as nib

TARGET_SPACING = (1.8, 1.8, 10.0)
TARGET_HW = 128
TARGET_SLICES = 16


def parse_ed_es(cfg_path):
    ed = es = None
    for line in open(cfg_path):
        if line.startswith("ED:"):
            ed = int(line.split(":")[1])
        elif line.startswith("ES:"):
            es = int(line.split(":")[1])
    return ed, es


def load_resampled_YXZ(path, is_seg=False):
    """Read with SimpleITK, resample to TARGET_SPACING in physical space, return the array in (Y, X, Z) order."""
    img = sitk.ReadImage(path)
    img = sitk.Cast(img, sitk.sitkUInt8) if is_seg else sitk.Cast(img, sitk.sitkFloat32)
    sp, n = img.GetSpacing(), img.GetSize()
    size = [max(1, int(round(n[i] * sp[i] / TARGET_SPACING[i]))) for i in range(3)]
    r = sitk.ResampleImageFilter()
    r.SetInterpolator(sitk.sitkNearestNeighbor if is_seg else sitk.sitkLinear)
    r.SetOutputSpacing(TARGET_SPACING)
    r.SetSize(size)
    r.SetOutputOrigin(img.GetOrigin())
    r.SetOutputDirection(img.GetDirection())
    r.SetDefaultPixelValue(0)
    arr_zyx = sitk.GetArrayFromImage(r.Execute(img))  # (Z, Y, X)
    return arr_zyx.transpose(1, 2, 0)  # now (Y, X, Z)


def center_crop_pad(arr, target, axis):
    n = arr.shape[axis]
    if n >= target:
        s0 = (n - target) // 2
        return np.take(arr, range(s0, s0 + target), axis=axis)
    p0 = (target - n) // 2
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (p0, target - n - p0)
    return np.pad(arr, pad)


def crop_pad(arr):
    arr = center_crop_pad(arr, TARGET_HW, 0)
    arr = center_crop_pad(arr, TARGET_HW, 1)
    return center_crop_pad(arr, TARGET_SLICES, 2)


def normalize(arr):
    mn, mx = arr.min(), arr.max()
    return ((arr - mn) / (mx - mn)).astype(np.float32) if mx > mn else arr.astype(np.float32)


def process(acdc_root, split, pid, frame_idx):
    base = f"{acdc_root}/{split}/{pid}"
    v = normalize(crop_pad(load_resampled_YXZ(f"{base}/{pid}_frame{frame_idx:02d}.nii.gz")))
    s = crop_pad(load_resampled_YXZ(f"{base}/{pid}_frame{frame_idx:02d}_gt.nii.gz", is_seg=True))
    return v, s


def compare(ref_root, pid, frame_tag, v, s):
    ref_v = nib.load(f"{ref_root}/volumes/{pid}_{frame_tag}.nii.gz").get_fdata().astype(np.float32)
    ref_s = np.rint(nib.load(f"{ref_root}/segs/{pid}_{frame_tag}.nii.gz").get_fdata()).astype(
        np.int64
    )
    print(
        f"{pid}_{frame_tag}: shape mine={v.shape} ref={ref_v.shape}  "
        f"label voxels differing={int((s.astype(np.int64) != ref_s).sum())}  "
        f"max |intensity difference|={float(np.abs(v - ref_v).max()):.6f}"
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--acdc-root", required=True, help="ACDC root directory (contains training/ and testing/)"
    )
    ap.add_argument(
        "--out", required=True, help="output directory (volumes/ and segs/ are created inside)"
    )
    ap.add_argument(
        "--patients",
        nargs="*",
        default=None,
        help="process only these patient IDs (default: all 150)",
    )
    ap.add_argument(
        "--compare-ref",
        default=None,
        help="directory of reference preprocessed data to compare with",
    )
    a = ap.parse_args()
    sitk.ProcessObject.SetGlobalWarningDisplay(False)

    aff = np.diag([TARGET_SPACING[0], TARGET_SPACING[1], TARGET_SPACING[2], 1.0])
    os.makedirs(f"{a.out}/volumes", exist_ok=True)
    os.makedirs(f"{a.out}/segs", exist_ok=True)
    for split in ("training", "testing"):
        sdir = f"{a.acdc_root}/{split}"
        if not os.path.isdir(sdir):
            continue
        for pid in sorted(p for p in os.listdir(sdir) if p.startswith("patient")):
            if a.patients and pid not in a.patients:
                continue
            ed, es = parse_ed_es(f"{sdir}/{pid}/Info.cfg")
            for tag, fr in (("ED", ed), ("ES", es)):
                v, s = process(a.acdc_root, split, pid, fr)
                nib.save(
                    nib.Nifti1Image(v.astype(np.float32), aff),
                    f"{a.out}/volumes/{pid}_{tag}.nii.gz",
                )
                nib.save(
                    nib.Nifti1Image(s.astype(np.int16), aff), f"{a.out}/segs/{pid}_{tag}.nii.gz"
                )
                if a.compare_ref:
                    compare(a.compare_ref, pid, tag, v, s)
            print(f"done {pid}", flush=True)


if __name__ == "__main__":
    main()
