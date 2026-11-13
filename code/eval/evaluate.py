#!/usr/bin/env python3
"""
Evaluation of AnisoMamba-Reg and the MambaMorph baseline on the ACDC test set.

Label Dice (RV, MYO, LV) and HD95 of the five fold models and of their flow ensemble, both registration
directions averaged. The per-subject results go to <out-dir>/<model>_persubj.csv and a summary table is printed.

usage: python evaluate.py --run-all --models ours [origin] [--gpu 0] [--out-dir DIR] [--folds 0 1 2 3 4]
Needs DATA_ROOT and EXP_ROOT (see README), a GPU, and the checkpoints <prefix>_cv5fold{0-4}/best_val_dice.pt in EXP_ROOT.

Modified by Min Sung Lee (2026): paths via environment variables; comparison-model branches removed.
"""

import os, sys, argparse, pickle, csv, time, subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amr_env as env

SELF = os.path.abspath(__file__)

MODELS = {
    "ours": dict(family="ours", prefix="CV_acd7full_featwarp_jp1_flip4scan_THW"),
    "origin": dict(family="origin", prefix="CV_origin_mm"),
}
LABELS = [1, 2, 3]
LNAME = {1: "RV", 2: "MYO", 3: "LV"}
VOXEL_SZ = np.array([1.8, 1.8, 10.0])
CONV = dict(align_corners=True, padding_mode="zeros")


def resolve_ckpts(spec, folds):
    paths = []
    for f in folds:
        p_exp = os.path.join(env.exp_root(), f"{spec['prefix']}_cv5fold{f}", "best_val_dice.pt")
        if not os.path.isfile(p_exp):
            raise FileNotFoundError(p_exp)
        paths.append(p_exp)
    return paths


def print_summary(model, rows, n_subjects):
    cols = [
        ("dice_RV", "Dice RV", 100),
        ("dice_MYO", "Dice MYO", 100),
        ("dice_LV", "Dice LV", 100),
        ("bidir_dice", "Dice mean", 100),
        ("hd95_mean", "HD95 (mm)", 1),
    ]
    val = {
        lv: [np.nanmean([r[k] for r in rr]) * sc for k, _, sc in cols] for lv, rr in rows.items()
    }
    print(f"\n{model}: ACDC test set, {n_subjects} subjects, both directions averaged (Dice in %)")
    print(f"{'level':<16}" + "".join(f"{h:>14}" for _, h, _ in cols))
    for lv, v in val.items():
        print(f"{lv:<16}" + "".join(f"{x:>14.2f}" for x in v))
    folds = np.array([v for lv, v in val.items() if lv.startswith("fold")])
    if len(folds) > 1:
        m, sd = folds.mean(0), folds.std(0, ddof=1)
        print(
            f"{'fold mean ± SD':<16}"
            + "".join(f"{f'{a_:.2f} ± {b_:.2f}':>14}" for a_, b_ in zip(m, sd))
        )


def worker(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ["NEURITE_BACKEND"] = "pytorch"
    os.environ["VXM_BACKEND"] = "pytorch"
    os.environ["OMP_NUM_THREADS"] = "4"
    import torch
    import torch.nn.functional as F
    import nibabel as nib
    from scipy.ndimage import binary_erosion
    from scipy.spatial import cKDTree

    torch.set_num_threads(4)
    device = "cuda"
    spec = MODELS[a.model]
    fam = spec["family"]
    t_start = time.time()

    ckpt_paths = resolve_ckpts(spec, a.folds)
    level_names = [f"fold{f}" for f in a.folds]

    sys.path.insert(0, env.MODEL_DIR)
    import TransMorph, configs_TransMorph as configs

    def build():
        if fam == "origin":
            from TransMorph import CONFIGS as CFGS

            return TransMorph.MambaMorphOri(CFGS["MambaMorphCardiac"], if_flip4scan=False)
        cfg = configs.get_3DReg_config_cardiac_aniso_siam()
        return TransMorph.MambaMorphOriAnisoLapSiam(
            cfg,
            scan_order="THW",
            if_featwarp=True,
            if_flip4scan=True,
            fusion_mode="sumdiff",
            shared_encoder=True,
        )

    def flow_of(m, mv, fx):
        with torch.no_grad():
            return m(mv, fx, return_pos_flow=True)["pos_flow"]

    models = []
    for p in ckpt_paths:
        m = build()
        m.load_state_dict(torch.load(p, map_location=device))
        m.to(device).eval()
        models.append(m)
    n_params = sum(p.numel() for p in models[0].parameters())
    n_enc = (
        sum(p.numel() for p in models[0].transformer.parameters())
        if hasattr(models[0], "transformer")
        else -1
    )
    print(f"[params] total={n_params} encoder={n_enc}", flush=True)
    t_loaded = time.time()

    if a.data_root:
        subjs = pickle.load(open(f"{a.data_root}/subjects.pkl", "rb"))
        vp = lambda pid: (
            f"{a.data_root}/volumes/{pid}_ED.nii.gz",
            f"{a.data_root}/volumes/{pid}_ES.nii.gz",
        )
        sp = lambda pid: (
            f"{a.data_root}/segs/{pid}_ED.nii.gz",
            f"{a.data_root}/segs/{pid}_ES.nii.gz",
        )
    else:
        with open(os.path.join(env.split_dir(), "acdc_test_sitk_subj.pkl"), "rb") as f:
            subjs = pickle.load(f)
        V = os.path.join(env.data_root(), "ACDC_preprocessed_sitk", "volumes") + os.sep
        S = os.path.join(env.data_root(), "ACDC_preprocessed_sitk", "segs") + os.sep
        vp = lambda pid: (f"{V}{pid}_ED.nii.gz", f"{V}{pid}_ES.nii.gz")
        sp = lambda pid: (f"{S}{pid}_ED.nii.gz", f"{S}{pid}_ES.nii.gz")
    if a.limit:
        subjs = subjs[: a.limit]
    load = lambda p: np.asanyarray(nib.load(p).dataobj).squeeze()

    def load_lab(p):
        if not a.data_root:
            return load(p).astype(int)
        raw = load(p)
        assert (
            np.issubdtype(raw.dtype, np.integer) or float(np.abs(raw - np.rint(raw)).max()) < 1e-3
        ), f"unexpected label dtype: {p} {raw.dtype}"
        out = np.rint(raw).astype(int)
        assert set(np.unique(out).tolist()) <= {
            0,
            1,
            2,
            3,
        }, f"unexpected label values: {p} {np.unique(out)}"
        return out

    shape = (128, 128, 16)
    grid = (
        torch.stack(torch.meshgrid([torch.arange(0, s) for s in shape], indexing="ij"))
        .unsqueeze(0)
        .float()
        .to(device)
    )

    def warp_nn(src, flow):
        loc = grid + flow
        for i in range(3):
            loc[:, i] = 2 * (loc[:, i] / (shape[i] - 1) - 0.5)
        loc = loc.permute(0, 2, 3, 4, 1)[..., [2, 1, 0]]
        return F.grid_sample(src, loc, mode="nearest", **CONV)

    def mm(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-8)

    to_t = lambda v: torch.from_numpy(mm(v)).float().to(device)[None, None]

    def dice_l(w, g):
        o = {}
        for lb in LABELS:
            p, q = w == lb, g == lb
            d = p.sum() + q.sum()
            o[lb] = float(2 * (p & q).sum() / d) if d > 0 else 1.0
        return o

    def hd95_l(w, g):
        o = {}
        for lb in LABELS:
            p = (w == lb).astype(np.uint8)
            q = (g == lb).astype(np.uint8)
            if p.sum() == 0 or q.sum() == 0:
                o[lb] = np.nan
                continue
            ps = p - binary_erosion(p).astype(np.uint8)
            qs = q - binary_erosion(q).astype(np.uint8)
            pp = np.array(np.where(ps)).T * VOXEL_SZ
            qq = np.array(np.where(qs)).T * VOXEL_SZ
            o[lb] = float(
                np.percentile(
                    np.concatenate([cKDTree(qq).query(pp)[0], cKDTree(pp).query(qq)[0]]), 95
                )
            )
        return o

    def seg_eval(flow, mv_s, fx_s):
        lbs = np.unique(fx_s)
        oh = np.stack([(mv_s == lb).astype(np.float32) for lb in lbs])
        w = warp_nn(torch.from_numpy(oh).float().to(device)[None], flow).squeeze(0).cpu().numpy()
        war = lbs[np.argmax(w, axis=0)]
        return dice_l(war, fx_s), hd95_l(war, fx_s)

    use_ens = (not a.no_ensemble) and len(models) > 1
    levels = list(level_names) + (["ensemble"] if use_ens else [])
    rows = {lv: [] for lv in levels}
    t0 = time.time()
    for pid in subjs:
        ed_v, es_v = [load(p) for p in vp(pid)]
        ed_s, es_s = [load_lab(p) for p in sp(pid)]
        per = {lv: {} for lv in levels}
        for dname, (mv_v, fx_v, mv_s, fx_s) in {
            "fwd": (es_v, ed_v, es_s, ed_s),
            "bwd": (ed_v, es_v, ed_s, es_s),
        }.items():
            mv_t, fx_t = to_t(mv_v), to_t(fx_v)
            flows = [flow_of(m, mv_t, fx_t) for m in models]
            fl = dict(zip(level_names, flows))
            if use_ens:
                fl["ensemble"] = torch.stack(flows).mean(0)
            for lv in levels:
                d, h = seg_eval(fl[lv], mv_s, fx_s)
                per[lv][dname] = (d, h)
        for lv, dd in per.items():
            (df, hf), (db, hb) = dd["fwd"], dd["bwd"]
            d = {lb: (df[lb] + db[lb]) / 2 for lb in LABELS}
            h = {lb: np.nanmean([hf[lb], hb[lb]]) for lb in LABELS}
            r = {"model": a.model, "level": lv, "pid": pid}
            for lb in LABELS:
                r[f"dice_{LNAME[lb]}"] = d[lb]
                r[f"hd95_{LNAME[lb]}"] = h[lb]
            r["bidir_dice"] = float(np.mean(list(d.values())))
            r["hd95_mean"] = float(np.nanmean(list(h.values())))
            r["dice_fwd"] = float(np.mean(list(df.values())))
            r["dice_bwd"] = float(np.mean(list(db.values())))
            rows[lv].append(r)
    t_end = time.time()

    os.makedirs(a.out_dir, exist_ok=True)
    allrows = [r for k in rows for r in rows[k]]
    out_csv = os.path.join(a.out_dir, f"{a.model}_persubj.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys()))
        w.writeheader()
        w.writerows(allrows)
    print(
        f"[done] {a.model} levels={levels} n={len(subjs)} load={t_loaded - t_start:.1f}s "
        f"eval={t_end - t0:.1f}s csv={out_csv}"
    )
    print_summary(a.model, rows, len(subjs))


def run_all(a):
    for m in a.models:
        cmd = [
            "nice",
            "-n",
            "19",
            sys.executable,
            SELF,
            "--worker",
            "--model",
            m,
            "--gpu",
            a.gpu,
            "--out-dir",
            a.out_dir,
            "--folds",
            *map(str, a.folds),
        ]
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run-all", action="store_true", help="evaluate every model of --models")
    p.add_argument("--models", nargs="+", default=["ours", "origin"], choices=list(MODELS))
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--gpu", default="0")
    p.add_argument("--out-dir", default=None, help="default: <EXP_ROOT>/eval")
    p.add_argument("--no-ensemble", action="store_true", help="skip the flow ensemble")
    p.add_argument(
        "--limit", type=int, default=0, help="only the first N test subjects (quick test)"
    )
    p.add_argument(
        "--data-root",
        default=None,
        help="root of another dataset in the ACDC_preprocessed layout (volumes/, segs/, subjects.pkl)",
    )
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--model", choices=list(MODELS), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.out_dir is None:
        a.out_dir = os.path.join(env.exp_root(), "eval")
    if a.worker:
        worker(a)
    elif a.run_all:
        run_all(a)
    else:
        p.error("use --run-all")
