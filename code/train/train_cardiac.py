"""
Training script for AnisoMamba-Reg and the MambaMorph baseline (--model mm).

Based on train_cross.py of MambaMorph (https://github.com/Guo-Stone/MambaMorph, MIT License,
Copyright (c) 2024 Guo-Stone), which in turn builds on the VoxelMorph training scripts
(https://github.com/voxelmorph/voxelmorph, Apache License 2.0, Copyright 2020 Adrian V. Dalca, as stated in the VoxelMorph script headers).
Modified by Min Sung Lee (2026): cardiac data pipeline, AnisoMamba-Reg model options, IC / Jacobian-penalty /
multi-scale losses, polynomial lr decay, validation-based checkpoint selection; removed unused model variants.
"""

import os
import sys
import math
import time
import random
import pickle
import datetime
import argparse
from contextlib import contextmanager

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

os.environ["NEURITE_BACKEND"] = "pytorch"
os.environ["VXM_BACKEND"] = "pytorch"
import voxelmorph as vxm
from voxelmorph.torch.layers import SpatialTransformer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import generators as src_generators
import losses as src_loss
from TransMorph import CONFIGS as CONFIGS_TM
import TransMorph as TransMorph

parser = argparse.ArgumentParser()

parser.add_argument(
    "--subj-train", required=True, help="pickle with the list of training subject IDs"
)
parser.add_argument(
    "--subj-val",
    required=False,
    default=None,
    help="pickle with the list of validation subject IDs (required for checkpoint selection)",
)
parser.add_argument("--subj-test", required=True, help="pickle with the list of test subject IDs")
parser.add_argument("--vol-path", required=True, help="preprocessed volumes dir")
parser.add_argument("--seg-path", required=True, help="preprocessed segs dir")
parser.add_argument("--model-dir", default="models")

parser.add_argument("--gpu", default="0")
parser.add_argument("--batch-size", type=int, default=1)
parser.add_argument("--epochs", type=int, default=500)
parser.add_argument(
    "--steps-per-epoch",
    type=int,
    default=10,
    help="interval in epochs between NNNN.pt snapshots (not the number of steps per epoch)",
)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument(
    "--no-amp", action="store_true", help="train in fp32 (used for all runs in the paper)"
)
parser.add_argument("--load-model", default=None)
parser.add_argument("--initial-epoch", type=int, default=0)
parser.add_argument("--cudnn-nondet", action="store_true")
parser.add_argument("--int-downsize", type=int, default=2)
parser.add_argument(
    "--aug-flip",
    action="store_true",
    help="random flip along H or W (one axis per step, probability 0.5; the slice axis is never flipped)",
)
parser.add_argument("--amsgrad", action="store_true", help="use AMSGrad in Adam")
parser.add_argument(
    "--lr-decay",
    action="store_true",
    help="polynomial lr decay: lr * (1 - epoch/epochs)^0.9, updated every epoch",
)

parser.add_argument(
    "--model",
    type=str,
    required=True,
    choices=["mm", "mm-aniso-lap-siam"],
    help="mm: MambaMorph baseline | mm-aniso-lap-siam: AnisoMamba-Reg",
)
parser.add_argument(
    "--config-key",
    type=str,
    default="MambaMorphCardiacAnisoSiam",
    help="key of CONFIGS (MambaMorphCardiac for --model mm, MambaMorphCardiacAnisoSiam for AnisoMamba-Reg)",
)
parser.add_argument(
    "--scan-order",
    type=str,
    default="THW",
    choices=["HWT", "THW", "HTW", "WHT", "WTH", "TWH"],
    help='base scan axis order of the Mamba layers (the paper "Baseline" row used HWT)',
)
parser.add_argument("--multiscan", action="store_true", help="2-scan: THW + TWH")
parser.add_argument("--multiscan4", action="store_true", help="4-scan: THW + TWH + HWT + WHT")
parser.add_argument(
    "--flip4scan", action="store_true", help="Flip4: THW + TWH, each forward and reversed"
)
parser.add_argument(
    "--tri6scan", action="store_true", help="6-scan: THW + HWT + WHT, each forward and reversed"
)
parser.add_argument(
    "--featwarp", action="store_true", help="feature warping of the source encoder skips (1/8, 1/4)"
)
parser.add_argument(
    "--nofine", action="store_true", help="no VecInt at the finest level (vel_full + pyramid_corr)"
)
parser.add_argument(
    "--direct-disp",
    action="store_true",
    help="direct displacement: remove VecInt at all pyramid levels (use together with --nofine)",
)
parser.add_argument(
    "--fusion-mode",
    default="sumdiff",
    choices=["sumdiff", "concat", "sum_only", "diff_only", "early"],
    help="sumdiff: sum/difference fusion (ours) | concat | early: early fusion (single encoder, no feature warping)",
)
parser.add_argument(
    "--patch-size",
    type=int,
    nargs=3,
    default=None,
    help="override the patch size of the config (default (4, 4, 1)), e.g. --patch-size 4 4 4",
)
parser.add_argument(
    "--no-shared-encoder",
    action="store_true",
    help="independent source / target encoders (parameters of the encoder doubled)",
)

parser.add_argument("--image-loss", default="ncc", choices=["ncc"])
parser.add_argument("--ncc-win", type=int, default=9, help="NCC window size")
parser.add_argument(
    "--lambda", type=float, dest="weight", default=0.1, help="weight of the gradient regularizer"
)
parser.add_argument(
    "--ms-lambda",
    type=float,
    default=0.0,
    help="weight of the multi-scale NCC loss on the pyramid levels (>0 activates)",
)
parser.add_argument(
    "--ic-lambda",
    type=float,
    default=0.0,
    help="weight of the inverse-consistency loss (an additional forward pass of the swapped pair)",
)
parser.add_argument(
    "--jp-lambda",
    type=float,
    default=0.0,
    help="weight of the Jacobian folding penalty (det J <= 0)",
)
parser.add_argument(
    "--ignore-label",
    type=int,
    nargs="+",
    default=[0],
    help="labels ignored in the Dice evaluation (default: 0 = background)",
)

args = parser.parse_args()
print(f"[MODE] UNSUPERVISED  (image_loss={args.image_loss})")


@contextmanager
def conditional_autocast(enabled):
    if enabled:
        with autocast():
            yield
    else:
        yield


with open(args.subj_train, "rb") as f:
    train_subject = pickle.load(f)
with open(args.subj_test, "rb") as f:
    test_subject = pickle.load(f)
if args.subj_val:
    with open(args.subj_val, "rb") as f:
        val_subject = pickle.load(f)
else:
    val_subject = None  # validation is skipped

# inshape / labels from the first training subject
data_example = vxm.py.utils.load_volfile(
    os.path.join(args.seg_path, train_subject[0] + "_ED.nii.gz")
)
inshape = data_example.shape
labels_in = np.unique(data_example).astype(int)
print(f"inshape={inshape}  labels={labels_in}")

# training: ES to ED and ED to ES of every subject, shuffled once per pass
generator = src_generators.volgen_cardiac_both(
    subjects=train_subject,
    vol_path=args.vol_path,
    seg_path=args.seg_path,
    labels=labels_in,
    batch_size=args.batch_size,
)
# validation: ES to ED pairs (the reverse direction is evaluated by swapping the inputs)
generator_val = (
    src_generators.volgen_cardiac(
        subjects=val_subject,
        vol_path=args.vol_path,
        seg_path=args.seg_path,
        labels=labels_in,
        batch_size=args.batch_size,
    )
    if val_subject
    else None
)

model_dir = args.model_dir
os.makedirs(model_dir, exist_ok=True)

if args.gpu:
    gpus = args.gpu.split(",")
    nb_gpus = len(gpus)
    device = "cuda"
    # respect CUDA_VISIBLE_DEVICES when it is already set (use it together with --gpu 0)
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    torch.backends.cudnn.deterministic = not args.cudnn_nondet
else:
    nb_gpus = 0
    device = "cpu"

config = CONFIGS_TM[args.config_key]
assert (
    tuple(config.img_size) == inshape
), f"config.img_size {config.img_size} != data inshape {inshape}"
if args.model == "mm":
    model = TransMorph.MambaMorphOri(config, if_flip4scan=args.flip4scan)
    if args.load_model:
        model.load_state_dict(torch.load(args.load_model))
elif args.model == "mm-aniso-lap-siam":
    if args.patch_size is not None:
        import copy as _copy

        config = _copy.deepcopy(config)
        config.patch_size = tuple(args.patch_size)
        print(f"[config override] patch_size = {config.patch_size}")
    model = TransMorph.MambaMorphOriAnisoLapSiam(
        config,
        scan_order=args.scan_order,
        if_nofine=args.nofine,
        if_featwarp=args.featwarp,
        if_multiscan=args.multiscan,
        if_multiscan4=args.multiscan4,
        if_flip4scan=args.flip4scan,
        if_tri6scan=args.tri6scan,
        fusion_mode=args.fusion_mode,
        shared_encoder=not args.no_shared_encoder,
        if_direct_disp=args.direct_disp,
    )
    if args.load_model:
        model.load_state_dict(torch.load(args.load_model))

if nb_gpus > 1:
    model = torch.nn.DataParallel(model)
    model.save = model.module.save

model.to(device)

# anisotropic: H,W x1/2 at each level, D fixed
_H, _W, _D = inshape
_ms_shapes = [
    (_H // 16, _W // 16, _D),
    (_H // 8, _W // 8, _D),
    (_H // 4, _W // 4, _D),
    (_H // 2, _W // 2, _D),
]
_ms_stns = [SpatialTransformer(sh).to(device) for sh in _ms_shapes] if args.ms_lambda > 0 else []
_ms_ncc = src_loss.NCC(win=[3] * 3).loss if args.ms_lambda > 0 else None
_ms_pool_factors = [16, 8, 4, 2]  # anisotropic pooling (H, W only)
_ms_weights = [0.25, 0.5, 0.75, 1.0]  # coarser level = lower weight

image_loss_func = src_loss.NCC(win=[args.ncc_win] * 3).loss
losses = [image_loss_func]
weights = [1]
losses += [src_loss.Grad("l2", loss_mult=args.int_downsize).loss]
weights += [args.weight]

# labels that enter the Dice evaluation
label_ignore = ~np.isin(labels_in, args.ignore_label)
label_ignore = torch.from_numpy(label_ignore).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, amsgrad=args.amsgrad)
if not args.no_amp:
    scaler = torch.cuda.amp.GradScaler()

train_rec_path = os.path.join(model_dir, "train_record.txt")
val_rec_path = os.path.join(model_dir, "val_record.txt")
for p in [train_rec_path, val_rec_path]:
    if os.path.exists(p):
        os.remove(p)

# every subject contributes two ordered pairs (ES to ED, ED to ES) per epoch: 2 x 80 = 160 steps with batch size 1
total_step = math.ceil(2 * len(train_subject) / args.batch_size)
lowest_loss = 1e3
min_loss = 1e3
best_val_dice = 0.0
train_loss_rec, val_loss_rec = [], []


def aug_flip(vols_list, segs_list):
    """Flip along H (axis 1) or W (axis 2), chosen uniformly; volumes and segmentations get the same flip."""
    ax = random.choice([1, 2])
    return (
        [np.flip(v, axis=ax).copy() for v in vols_list],
        [np.flip(s, axis=ax).copy() for s in segs_list],
    )


zero_flow = np.zeros(
    (args.batch_size, *tuple([int(d / args.int_downsize) for d in inshape]), len(inshape)),
    dtype="float32",
)

for epoch in range(args.initial_epoch, args.epochs):
    print(f"Epoch {epoch + 1} / {args.epochs}")
    if args.lr_decay:
        cur_lr = round(args.lr * (1 - epoch / args.epochs) ** 0.9, 8)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
    epoch_loss, epoch_total_loss = [], []
    step_start_time = time.time()
    train_rec = open(train_rec_path, "a")
    val_rec = open(val_rec_path, "a")
    model.train()

    for step in range(total_step):
        _gen_out = next(generator)
        vols, segs = _gen_out[0], _gen_out[1]
        if args.aug_flip and random.random() > 0.5:
            vols, segs = aug_flip(vols, segs)
        inputs = [vols[0], vols[1]]

        y_true = [vols[1], zero_flow]
        inputs_t = [torch.from_numpy(d).to(device).float().permute(0, 4, 1, 2, 3) for d in inputs]
        y_true_t = [torch.from_numpy(d).to(device).float().permute(0, 4, 1, 2, 3) for d in y_true]

        with conditional_autocast(not args.no_amp):
            ret_dict = model(*inputs_t, return_pos_flow=True)
            moved_vol = ret_dict["moved_vol"]
            preint_flow = ret_dict["preint_flow"]
            # NCC: moved_vol vs fixed_vol, gradient regularizer on the (pre-integration) velocity field
            y_pred = (moved_vol, preint_flow)

            loss = 0
            loss_list = []
            for n, loss_fn in enumerate(losses):
                curr = loss_fn(y_true_t[n], y_pred[n]) * weights[n]
                loss_list.append(curr.item())
                loss += curr

            # multi-scale NCC on the pyramid flows (pyramid models only)
            if args.ms_lambda > 0 and "multi_flows" in ret_dict and ret_dict["multi_flows"]:
                src_t = inputs_t[0]  # (B,1,H,W,D)
                tgt_t = inputs_t[1]
                for acc_l, pf, w, stn_l in zip(
                    ret_dict["multi_flows"], _ms_pool_factors, _ms_weights, _ms_stns
                ):
                    src_ds = F.avg_pool3d(src_t, kernel_size=(pf, pf, 1), stride=(pf, pf, 1))
                    tgt_ds = F.avg_pool3d(tgt_t, kernel_size=(pf, pf, 1), stride=(pf, pf, 1))
                    warped = stn_l(src_ds, acc_l)
                    loss += _ms_ncc(tgt_ds, warped) * w * args.ms_lambda

            # inverse-consistency loss (flow level): additional forward pass of the swapped pair
            if args.ic_lambda > 0:
                ret_bwd = model(inputs_t[1], inputs_t[0], return_pos_flow=True)
                flow_fwd = ret_dict["preint_flow"]
                flow_bwd = ret_bwd["preint_flow"]
                loss += torch.mean((flow_fwd + flow_bwd) ** 2) * args.ic_lambda

            # Jacobian folding penalty
            if args.jp_lambda > 0:
                pf = ret_dict["pos_flow"]  # (B, 3, H, W, D)
                u, v, w = pf[:, 0], pf[:, 1], pf[:, 2]
                ux = u[:, 1:, :-1, :-1] - u[:, :-1, :-1, :-1]
                uy = u[:, :-1, 1:, :-1] - u[:, :-1, :-1, :-1]
                uz = u[:, :-1, :-1, 1:] - u[:, :-1, :-1, :-1]
                vx = v[:, 1:, :-1, :-1] - v[:, :-1, :-1, :-1]
                vy = v[:, :-1, 1:, :-1] - v[:, :-1, :-1, :-1]
                vz = v[:, :-1, :-1, 1:] - v[:, :-1, :-1, :-1]
                wx = w[:, 1:, :-1, :-1] - w[:, :-1, :-1, :-1]
                wy = w[:, :-1, 1:, :-1] - w[:, :-1, :-1, :-1]
                wz = w[:, :-1, :-1, 1:] - w[:, :-1, :-1, :-1]
                det = (
                    (1 + ux) * ((1 + vy) * (1 + wz) - vz * wy)
                    - uy * (vx * (1 + wz) - vz * wx)
                    + uz * (vx * wy - (1 + vy) * wx)
                )
                loss += torch.mean(torch.clamp(-det, min=0) ** 2) * args.jp_lambda

        epoch_loss.append(loss_list)
        epoch_total_loss.append(loss.item())

        # skip the batch when the forward pass produced a NaN / Inf loss
        if not torch.isfinite(loss):
            print(f"  [WARN] non-finite loss {loss.item()}, skipping batch", flush=True)
            optimizer.zero_grad()
            continue

        optimizer.zero_grad()
        if not args.no_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    losses_info = ", ".join(["%.4e" % f for f in np.mean(epoch_loss, axis=0)])
    loss_info = "loss: %.4e  (%s)" % (np.mean(epoch_total_loss), losses_info)
    print(f"Epoch {epoch+1}/{args.epochs} - {loss_info}", flush=True)

    train_rec.write(f"Epoch {epoch+1} {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    train_rec.write(f"{round(np.mean(epoch_total_loss),6)}, {losses_info}\n")
    train_loss_rec.append(np.mean(epoch_total_loss))

    if epoch % args.steps_per_epoch == 0 and epoch > 0:
        ckpt = os.path.join(model_dir, "%04d.pt" % epoch)
        torch.save(model.state_dict(), ckpt)

    if np.mean(epoch_total_loss) < lowest_loss:
        ckpt = os.path.join(model_dir, "min_train.pt")
        torch.save(model.state_dict(), ckpt)
        lowest_loss = np.mean(epoch_total_loss)

    if val_subject:
        with torch.no_grad():
            model.eval()
            val_total_loss, val_loss = [], []
            val_dice_list = []

            transform_nearest = SpatialTransformer(inshape, mode="nearest").to(device)

            for _ in range(math.ceil(len(val_subject) / args.batch_size)):
                vols, segs = next(generator_val)
                inputs = [vols[0], vols[1]]

                y_true = [vols[1], zero_flow]
                inputs_t = [
                    torch.from_numpy(d).to(device).float().permute(0, 4, 1, 2, 3) for d in inputs
                ]
                y_true_t = [
                    torch.from_numpy(d).to(device).float().permute(0, 4, 1, 2, 3) for d in y_true
                ]

                with conditional_autocast(not args.no_amp):
                    ret_dict = model(*inputs_t, return_pos_flow=True)
                    moved_vol = ret_dict["moved_vol"]
                    pos_flow = ret_dict["pos_flow"]
                    preint_flow = ret_dict["preint_flow"]
                    y_pred = (moved_vol, preint_flow)
                    lv, ll = 0, []
                    for n, loss_fn in enumerate(losses):
                        c = loss_fn(y_true_t[n], y_pred[n]) * weights[n]
                        ll.append(c.item())
                        lv += c
                    val_loss.append(ll)
                    val_total_loss.append(lv.item())

                # Forward: moving to fixed (nearest-neighbor warping of the one-hot label maps)
                src_label = torch.from_numpy(segs[0]).to(device).float().permute(0, 4, 1, 2, 3)
                warped_fwd = transform_nearest(src_label, pos_flow).cpu().numpy()
                _dice_fwd = []
                for _b in range(warped_fwd.shape[0]):
                    _w = np.argmax(warped_fwd[_b], axis=0)
                    _f = np.argmax(segs[1][_b], axis=-1)
                    _ov = vxm.py.utils.dice(_w, _f, include_zero=True)
                    _dice_fwd.append(np.mean(_ov[label_ignore.cpu().numpy()]))

                # Reverse: fixed to moving (second direction of the BiDir validation Dice)
                with conditional_autocast(not args.no_amp):
                    ret_rev = model(inputs_t[1], inputs_t[0], return_pos_flow=True)
                    pos_flow_rev = ret_rev["pos_flow"]
                src_label_rev = torch.from_numpy(segs[1]).to(device).float().permute(0, 4, 1, 2, 3)
                warped_rev = transform_nearest(src_label_rev, pos_flow_rev).cpu().numpy()
                _dice_rev = []
                for _b in range(warped_rev.shape[0]):
                    _w = np.argmax(warped_rev[_b], axis=0)
                    _f = np.argmax(segs[0][_b], axis=-1)
                    _ov = vxm.py.utils.dice(_w, _f, include_zero=True)
                    _dice_rev.append(np.mean(_ov[label_ignore.cpu().numpy()]))

                val_dice_list.append((np.mean(_dice_fwd) + np.mean(_dice_rev)) / 2.0)

            vi = ", ".join(["%.4e" % f for f in np.mean(val_loss, axis=0)])
            val_msg = f"---Validation Loss: {round(np.mean(val_total_loss),6)} ({vi})"
            if val_dice_list:
                val_msg += f"  Val BiDir Dice: {np.mean(val_dice_list):.4f}"
            print(val_msg)

            val_rec.write(
                f"Epoch {epoch+1} {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )
            val_rec.write(f"{round(np.mean(val_total_loss),6)}, {vi}\n")
            val_loss_rec.append(round(np.mean(val_total_loss), 6))

            if np.mean(val_total_loss) < min_loss:
                ckpt = os.path.join(model_dir, "min_val.pt")
                torch.save(model.state_dict(), ckpt)
                min_loss = np.mean(val_total_loss)

            # checkpoint selection: highest mean BiDir validation Dice (strictly larger than the best so far)
            if val_dice_list and np.mean(val_dice_list) > best_val_dice:
                ckpt = os.path.join(model_dir, "best_val_dice.pt")
                torch.save(model.state_dict(), ckpt)
                best_val_dice = np.mean(val_dice_list)
                print(f"  [best_val_dice] {best_val_dice:.4f} saved")

    elapsed = round((time.time() - step_start_time) / 60, 3)
    print(f"-----This epoch takes {elapsed} min.\n")
    train_rec.close()
    val_rec.close()

print(f"Min train loss: {lowest_loss}")

_plot_targets = [(train_loss_rec, "Train loss", "train_loss.png")]
if val_subject and val_loss_rec:
    _plot_targets.append((val_loss_rec, "Validation loss", "val_loss.png"))
for arr, title, fname in _plot_targets:
    plt.plot(arr)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(os.path.join(model_dir, fname))
    plt.close()

ckpt = os.path.join(model_dir, "%04d.pt" % args.epochs)
torch.save(model.state_dict(), ckpt)

if test_subject:
    np.random.seed(0)
    # best_val_dice.pt if it exists, otherwise min_train.pt
    _ckpt_candidates = ["best_val_dice.pt", "min_train.pt"]
    _ckpt_load = next(
        (
            os.path.join(model_dir, c)
            for c in _ckpt_candidates
            if os.path.exists(os.path.join(model_dir, c))
        ),
        None,
    )
    print(f"[TEST] loading checkpoint: {_ckpt_load}")
    model.load_state_dict(torch.load(_ckpt_load))
    model.to(device)
    model.eval()
    transform_test = SpatialTransformer(inshape, mode="nearest")
    transform_test.to(device)

    load_p = dict(np_var="vol", add_batch_axis=True, add_feat_axis=True)
    dice_list = []
    with torch.no_grad():
        for pid in test_subject:
            ed_vol = vxm.py.utils.load_volfile(
                os.path.join(args.vol_path, f"{pid}_ED.nii.gz"), **load_p
            )
            es_vol = vxm.py.utils.load_volfile(
                os.path.join(args.vol_path, f"{pid}_ES.nii.gz"), **load_p
            )
            ed_seg = vxm.py.utils.load_volfile(
                os.path.join(args.seg_path, f"{pid}_ED.nii.gz"), **dict(load_p, np_var="seg")
            )
            es_seg = vxm.py.utils.load_volfile(
                os.path.join(args.seg_path, f"{pid}_ES.nii.gz"), **dict(load_p, np_var="seg")
            )

            ed_seg_oh = src_generators.split_seg_global(ed_seg.astype(int), labels_in)
            es_seg_oh = src_generators.split_seg_global(es_seg.astype(int), labels_in)

            inp_ed = (
                torch.from_numpy(src_generators.minmax_norm(ed_vol))
                .to(device)
                .float()
                .permute(0, 4, 1, 2, 3)
            )
            inp_es = (
                torch.from_numpy(src_generators.minmax_norm(es_vol))
                .to(device)
                .float()
                .permute(0, 4, 1, 2, 3)
            )
            ret = model(inp_es, inp_ed, return_pos_flow=True)  # ES to ED
            warp = ret["pos_flow"]

            inp_seg = torch.from_numpy(es_seg_oh).to(device).float().permute(0, 4, 1, 2, 3)
            warped_seg = transform_test(inp_seg, warp).squeeze().cpu().numpy()

            overlap = vxm.py.utils.dice(
                np.argmax(warped_seg, axis=0),
                np.argmax(ed_seg_oh, axis=-1).squeeze(),
                include_zero=True,
            )
            dice = np.mean(overlap[label_ignore.cpu().numpy()])
            dice_list.append(dice)
            print(f"  {pid}  Dice={dice:.4f}")

    print(f"\n**TEST: Avg Dice {np.mean(dice_list):.4f} +/- {np.std(dice_list):.4f}")
    with open(os.path.join(model_dir, "val_record.txt"), "a") as f:
        f.write(f"TEST {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{round(np.mean(dice_list),6)} +/- {round(np.std(dice_list),6)}\n")

print("-" * 75)
print("-" * 30 + "Finish" + "-" * 30)
