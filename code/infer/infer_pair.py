#!/usr/bin/env python3
"""
Single-pair inference: registers one ED/ES pair and writes the warped image and the displacement field.
usage: python code/infer/infer_pair.py --ed ED.nii.gz --es ES.nii.gz --ckpt CKPT [CKPT ...] --out-dir OUT [--direction es2ed|ed2es] [--moving-label LABEL.nii.gz] [--flow-format npz|nii]
Input: preprocessed 128x128x16 NIfTI (1.8x1.8x10 mm); several checkpoints give a flow ensemble; a GPU is required.
Output: warped.nii.gz, flow.npz ((3, H, W, D), voxel units), warped_label.nii.gz (with --moving-label), infer_info.json.
"""

import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(HERE, "..", "model"))
SHAPE = (128, 128, 16)
SPACING = (1.8, 1.8, 10.0)


def get_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--ed", required=True, help="preprocessed ED volume (NIfTI, 128x128x16)")
    p.add_argument("--es", required=True, help="preprocessed ES volume (NIfTI, 128x128x16)")
    p.add_argument(
        "--ckpt", nargs="+", required=True, help="one checkpoint, or several for the flow ensemble"
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--direction",
        default="es2ed",
        choices=["es2ed", "ed2es"],
        help="es2ed: moving = ES, fixed = ED (default); ed2es: the reverse",
    )
    p.add_argument(
        "--moving-label",
        default=None,
        help="label map (NIfTI) of the moving image, warped with nearest neighbor",
    )
    p.add_argument("--flow-format", default="npz", choices=["npz", "nii"])
    p.add_argument("--gpu", default="0")
    p.add_argument(
        "--model-type",
        default="aniso-lap-siam",
        choices=["aniso-lap-siam", "origin"],
        help="origin = MambaMorph baseline (MambaMorphOri)",
    )
    p.add_argument("--featwarp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--flip4scan", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--scan-order", default="THW", choices=["HWT", "THW", "HTW", "WHT", "WTH", "TWH"]
    )
    p.add_argument("--multiscan", action="store_true")
    p.add_argument("--multiscan4", action="store_true")
    p.add_argument("--tri6scan", action="store_true")
    p.add_argument(
        "--fusion-mode",
        default="sumdiff",
        choices=["sumdiff", "concat", "sum_only", "diff_only", "early"],
    )
    p.add_argument("--patch-size", type=int, nargs=3, default=None)
    p.add_argument("--no-shared-encoder", action="store_true")
    p.add_argument("--direct-disp", action="store_true")
    p.add_argument("--nofine", action="store_true")
    return p.parse_args(argv)


# the model is built with the same options as in train_cardiac.py and evaluate.py
def build_and_load(args, ckpt, device, torch, TransMorph, configs):
    if args.model_type == "origin":
        from TransMorph import CONFIGS as CFGS

        m = TransMorph.MambaMorphOri(CFGS["MambaMorphCardiac"], if_flip4scan=args.flip4scan)
    else:
        config = configs.get_3DReg_config_cardiac_aniso_siam()
        if args.patch_size is not None:
            import copy

            config = copy.deepcopy(config)
            config.patch_size = tuple(args.patch_size)
        m = TransMorph.MambaMorphOriAnisoLapSiam(
            config,
            scan_order=args.scan_order,
            if_featwarp=args.featwarp,
            if_flip4scan=args.flip4scan,
            if_multiscan=args.multiscan,
            if_multiscan4=args.multiscan4,
            if_tri6scan=args.tri6scan,
            fusion_mode=args.fusion_mode,
            shared_encoder=not args.no_shared_encoder,
            if_direct_disp=args.direct_disp,
            if_nofine=args.nofine,
        )
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.to(device).eval()
    return m


def minmax(x):
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn + 1e-8)


def to_tensor(v, torch, device):
    return torch.from_numpy(minmax(v)).float().to(device).unsqueeze(0).unsqueeze(0)


def get_flow(model, mv_t, fx_t, torch):
    with torch.no_grad():
        return model(mv_t, fx_t, return_pos_flow=True)["pos_flow"]


def ensemble_flow(models, mv_t, fx_t, torch):
    flows = [get_flow(m, mv_t, fx_t, torch) for m in models]
    return torch.stack(flows, dim=0).mean(dim=0)


def warp_label(flow, mv_seg, stn_nn, torch, np, device):
    all_lb = np.unique(mv_seg)
    seg_oh = np.stack([(mv_seg == lb).astype(np.float32) for lb in all_lb])
    warped = (
        stn_nn(torch.from_numpy(seg_oh).float().to(device).unsqueeze(0), flow)
        .squeeze(0)
        .cpu()
        .numpy()
    )
    return all_lb[np.argmax(warped, axis=0)]


def load_vol(path, np, nib, what):
    img = nib.load(path)
    v = np.asanyarray(img.dataobj).squeeze()
    if tuple(v.shape) != SHAPE:
        sys.exit(
            f"{what}: shape {tuple(v.shape)} != {SHAPE}; the input must be preprocessed (code/preprocess/preprocess_acdc.py)"
        )
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if any(abs(a - b) > 0.05 for a, b in zip(zooms, SPACING)):
        print(f"[warning] {what}: voxel size {zooms} differs from {SPACING}", file=sys.stderr)
    return v


def main(argv=None):
    args = get_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["NEURITE_BACKEND"] = "pytorch"
    os.environ["VXM_BACKEND"] = "pytorch"
    import numpy as np
    import nibabel as nib
    import torch

    if not torch.cuda.is_available():
        sys.exit("a CUDA GPU is required (mamba-ssm kernels)")
    sys.path.insert(0, MODEL_DIR)
    import TransMorph
    import configs_TransMorph as configs
    from voxelmorph.torch.layers import SpatialTransformer

    device = "cuda"
    for c in args.ckpt:
        if not os.path.isfile(c):
            sys.exit(f"checkpoint not found: {c}")
    os.makedirs(args.out_dir, exist_ok=True)

    ed = load_vol(args.ed, np, nib, "--ed")
    es = load_vol(args.es, np, nib, "--es")
    mv, fx = (es, ed) if args.direction == "es2ed" else (ed, es)
    mv_t, fx_t = to_tensor(mv, torch, device), to_tensor(fx, torch, device)

    models = [build_and_load(args, c, device, torch, TransMorph, configs) for c in args.ckpt]
    flow = (
        get_flow(models[0], mv_t, fx_t, torch)
        if len(models) == 1
        else ensemble_flow(models, mv_t, fx_t, torch)
    )

    stn_img = SpatialTransformer(SHAPE).to(device)
    with torch.no_grad():
        warped = stn_img(mv_t, flow).squeeze().cpu().numpy().astype(np.float32)
    flow_np = flow.squeeze(0).cpu().numpy().astype(np.float32)  # (3, H, W, D), voxel units

    aff = np.diag([SPACING[0], SPACING[1], SPACING[2], 1.0])
    nib.save(nib.Nifti1Image(warped, aff), os.path.join(args.out_dir, "warped.nii.gz"))
    if args.flow_format == "npz":
        np.savez_compressed(os.path.join(args.out_dir, "flow.npz"), flow=flow_np)
    else:
        nib.save(
            nib.Nifti1Image(np.moveaxis(flow_np, 0, -1).astype(np.float32), aff),
            os.path.join(args.out_dir, "flow.nii.gz"),
        )
    if args.moving_label:
        lab = np.rint(np.asanyarray(nib.load(args.moving_label).dataobj).squeeze()).astype(int)
        if tuple(lab.shape) != SHAPE:
            sys.exit(f"--moving-label: shape {tuple(lab.shape)} != {SHAPE}")
        stn_nn = SpatialTransformer(SHAPE, mode="nearest").to(device)
        wl = warp_label(flow, lab, stn_nn, torch, np, device)
        nib.save(
            nib.Nifti1Image(wl.astype(np.int16), aff),
            os.path.join(args.out_dir, "warped_label.nii.gz"),
        )

    info = dict(vars(args))
    info["n_checkpoints"] = len(args.ckpt)
    info["flow_shape"] = list(flow_np.shape)
    info["flow_range_voxels"] = [float(flow_np.min()), float(flow_np.max())]
    with open(os.path.join(args.out_dir, "infer_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(
        f"[done] direction={args.direction} checkpoints={len(args.ckpt)} out-dir={args.out_dir} "
        f"(flow {flow_np.shape}, range {flow_np.min():.2f} .. {flow_np.max():.2f} voxels)"
    )


if __name__ == "__main__":
    main()
