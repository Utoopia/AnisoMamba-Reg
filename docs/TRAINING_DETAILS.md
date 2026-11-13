# Training details

Training protocol, loss weights, data preparation and known limitations. Commands run from the repository root.

## Training protocol

Protocol of all runs (`code/train/train_cardiac.py`):

* 500 epochs. One epoch is one shuffled pass over the 160 ordered training pairs (80 subjects, two directions each), which is 160 optimizer steps, so 80,000 steps in total. Batch size is 1.
* `--steps-per-epoch` (10 in all runs) is only the interval in epochs between `NNNN.pt` snapshots.
* Adam with AMSGrad, learning rate 1e-4 with polynomial decay `lr (1 - epoch/epochs)^0.9` per epoch, fp32 (`--no-amp`), gradient-norm clipping at 1.0.
* Augmentation: random flip along H or W (one axis per step, probability 0.5, never the slice axis) of both images and the label maps. No other augmentation.
* Loss of AnisoMamba-Reg: NCC (window 9) + 0.1 x gradient (L2) + 0.5 x multi-scale NCC (window 3, average pooling by (r, r, 1) for r = 16, 8, 4, 2, weights 0.25 / 0.5 / 0.75 / 1.0 from coarse to fine) + 1.0 x inverse consistency + 1.0 x Jacobian folding penalty.
* The gradient term has an effective coefficient of 0.2, not 0.1. `--lambda 0.1` is the weight, and the loss function `Grad("l2", loss_mult=args.int_downsize)` multiplies the mean squared difference by `loss_mult` = 2 (`--int-downsize` default 2).
* After every epoch both directions of the 20 validation subjects are evaluated (mean label Dice of RV, MYO, LV). `best_val_dice.pt` is overwritten when this value is strictly larger than the best so far. It is the checkpoint used for testing.
  For Flip4 the last improvement was at epoch 35, 22, 42, 16 and 30 (folds 0-4) and the validation Dice fell afterwards (fold 0: 0.811 at epoch 35, 0.797 at epoch 500). The selected checkpoints come from early epochs.

The README has the command for one fold.

`--scan-order` is the order in which the tokens are flattened. The last letter is the fastest varying axis, and T is the slice axis. The default THW together with `--flip4scan` gives the Flip4 scan of the paper (the in-plane orders THW and TWH, each forward and reversed). The paper names a path by its fastest axis first and uses H and W for the second and the first array axis, so THW, TWH and HWT correspond to HWD, WHD and DHW of the paper. The Baseline row of the paper (slice axis varying fastest) used `--scan-order HWT` without `--flip4scan`.

The MambaMorph baseline uses `--model mm --config-key MambaMorphCardiac` with the same common arguments and without `--ic-lambda`, `--ms-lambda`, `--jp-lambda`, `--featwarp`, `--scan-order` and `--flip4scan`. Its run folder is `CV_origin_mm`.

## Environment variables

| variable | meaning |
|---|---|
| `DATA_ROOT` | contains `ACDC_preprocessed_sitk/{volumes,segs}/` |
| `EXP_ROOT` | training runs (`<run>_cv5fold{0-4}/best_val_dice.pt`); `evaluate.py` reads the checkpoints from here and writes its results to `<EXP_ROOT>/eval` (default `$AMR_WORKSPACE/results/exp_main`) |
| `SPLIT_DIR` | `cv5_fold*_{train,val}.pkl` and `acdc_test_sitk_subj.pkl` (default `<repo>/splits`) |
| `AMR_WORKSPACE` | used by `evaluate.py` when `DATA_ROOT` or `EXP_ROOT` is not set |

Paths must not contain spaces. Training and evaluation must use the same `EXP_ROOT`.

## Data preparation

1. ACDC: download from https://www.creatis.insa-lyon.fr/Challenge/acdc/ (see the README for the terms of use). Citation: O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?", IEEE TMI 37(11), 2018, doi:10.1109/TMI.2018.2837502.
2. Preprocessing to 1.8 x 1.8 x 10 mm, 128 x 128 x 16, min-max normalized per volume: run `preprocess_acdc.py`.
   ```bash
   python code/preprocess/preprocess_acdc.py --acdc-root /path/to/ACDC --out $DATA_ROOT/ACDC_preprocessed_sitk
   ```
   The script that made the data of the paper was not kept. `preprocess_acdc.py` was written to match it and gives bit-identical volumes and identical label maps for all 150 patients when compared with the data of the paper.
3. Splits: use the files in `splits/` (`cv5_fold{0-4}_{train,val}.pkl` with 80 and 20 subjects of patient001-100, and `acdc_test_sitk_subj.pkl` with patient101-150).
   The generator that made the splits of the paper had no seed and is not part of this repository, so the splits cannot be regenerated.

## Known limitations

* The training script sets no random seed, so retrained numbers differ slightly from the paper.
* The training logs do not record the arguments. The command in the README is taken from the launch scripts of the paper runs.
