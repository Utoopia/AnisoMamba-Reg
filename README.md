# AnisoMamba-Reg
[![Pytorch](https://img.shields.io/badge/Implemented%20in-Pytorch-red.svg)](https://pytorch.org/) <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>

This repository is the official implementation of "AnisoMamba-Reg: A Mamba-Based Laplacian Pyramid Network for Unsupervised Deformable Registration of Anisotropic Cardiac Cine MRI" by Min Sung Lee, Hak Jin Lee, Hye Won Lee and Jin Kyu Gahm. The paper is in preparation.

**Checkpoints are not released, so the models have to be retrained.**

## Highlights

- Unsupervised registration of end-diastole and end-systole cardiac cine MRI. The segmentations are used only for validation and testing. Five-fold cross-validation on ACDC (test subjects 101-150).
- Slice-preserving design: the patch embedding (4, 4, 1), the patch merging (2, 2, 1) and the pyramid reduce the resolution only in-plane, so the slice axis is never down-sampled. The encoder uses a Flip4 scan (two in-plane scan orders, each forward and reversed, sharing one Mamba module per stage).
- A Siamese shared encoder (sum and difference fusion) and a 4-level Laplacian-pyramid decoder with feature warping, 23,751,039 parameters. Trained with NCC, gradient, multi-scale NCC, inverse consistency and Jacobian folding penalty.

## Results

ACDC test set (50 subjects). Mean Dice (%) of RV, MYO and LV over both registration directions. Mean and SD over the five fold models. Numbers are those reported in the paper.

| Method | Dice (%) |
|---|---|
| Initial (unregistered) | 58.14 |
| MambaMorph (w/o extractor) | 74.12 ± 0.36 |
| LapWarp | 78.05 ± 0.36 |
| LapWarp (our loss) | 80.04 ± 0.14 |
| AnisoMamba-Reg (ours) | 80.43 ± 0.25 |
| AnisoMamba-Reg (ours), flow ensemble of the five fold models | 80.86 |

LapWarp (our loss) is LapWarp trained with the loss of AnisoMamba-Reg, without the inverse-consistency term.

<div align=center><img width=100% src="./figures/qualitative_patient102_ensemble.png"/></div>

Moving and fixed images and segmentations, the warped segmentations (top row) and the Jacobian determinant maps (bottom row) of patient102. Voxels with a determinant of 0 or less are outlined in yellow. The figure is derived from ACDC data (CC BY-NC-SA 4.0).

## Installation

- Python 3.10
- CUDA 12.1
- PyTorch 2.5.1
- mamba-ssm 2.2.4
- GPU: NVIDIA H100 PCIe (80 GB), one GPU per process

mamba-ssm 2.2.4 is installed with `--no-build-isolation`, so that it uses the installed PyTorch (pip would otherwise pick a different one). transformers is pinned because newer versions break mamba-ssm 2.2.4. If no prebuilt wheel is found, mamba-ssm is compiled from source, which requires nvcc (CUDA 12.1). causal-conv1d was not installed for the AnisoMamba-Reg runs (mamba-ssm then uses `torch.nn.Conv1d`).

```bash
conda create -n amr python=3.10 && conda activate amr
pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121
pip install ninja transformers==4.39.3
pip install mamba-ssm==2.2.4 --no-build-isolation
pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
```

## Dataset Preparation

We use the ACDC cardiac cine-MRI dataset, which is available for non-commercial research only. Please download it from the [official page](https://www.creatis.insa-lyon.fr/Challenge/acdc/), cite Bernard et al. (IEEE TMI, 2018) and follow its terms of use (CC BY-NC-SA 4.0). The data is not included in this repository.

Preprocess the data to 1.8 x 1.8 x 10 mm, 128 x 128 x 16. `DATA_ROOT` is the folder for the preprocessed data.

```bash
export DATA_ROOT=/path/ws
python code/preprocess/preprocess_acdc.py \
    --acdc-root /path/to/ACDC --out $DATA_ROOT/ACDC_preprocessed_sitk
```

The cross-validation splits of the paper are in `splits/`. The preprocessing details are in [`docs/TRAINING_DETAILS.md`](docs/TRAINING_DETAILS.md).

## Training

The protocol and the loss weights are in [`docs/TRAINING_DETAILS.md`](docs/TRAINING_DETAILS.md). Run the commands from the repository root. `EXP_ROOT` is the folder for the training runs.

```bash
export DATA_ROOT=/path/ws
export EXP_ROOT=/path/ws/results/exp_main
export GPU=0
```

Train AnisoMamba-Reg on one fold (fold 0 here):

```bash
F=0
EXP_DIR=$EXP_ROOT/CV_acd7full_featwarp_jp1_flip4scan_THW_cv5fold$F
mkdir -p $EXP_DIR
python code/train/train_cardiac.py \
    --subj-train splits/cv5_fold${F}_train.pkl \
    --subj-val splits/cv5_fold${F}_val.pkl \
    --subj-test splits/acdc_test_sitk_subj.pkl \
    --vol-path $DATA_ROOT/ACDC_preprocessed_sitk/volumes/ \
    --seg-path $DATA_ROOT/ACDC_preprocessed_sitk/segs/ \
    --model mm-aniso-lap-siam --config-key MambaMorphCardiacAnisoSiam \
    --model-dir $EXP_DIR --gpu $GPU --batch-size 1 \
    --epochs 500 --steps-per-epoch 10 --lr 1e-4 \
    --no-amp --aug-flip --lr-decay --amsgrad \
    --image-loss ncc --lambda 0.1 --ic-lambda 1.0 \
    --ms-lambda 0.5 --featwarp --jp-lambda 1.0 \
    --scan-order THW --flip4scan --seed 1234 2>&1 | tee $EXP_DIR/train.log
```

Repeat for F = 0 to 4.

## Evaluation and Inference

Dice and HD95 of the five fold models and their flow ensemble:

```bash
python code/eval/evaluate.py --run-all --models ours
```

One ED/ES pair, flow ensemble of the five fold models:

```bash
python code/infer/infer_pair.py \
    --ed $DATA_ROOT/ACDC_preprocessed_sitk/volumes/patient101_ED.nii.gz \
    --es $DATA_ROOT/ACDC_preprocessed_sitk/volumes/patient101_ES.nii.gz \
    --ckpt $EXP_ROOT/CV_acd7full_featwarp_jp1_flip4scan_THW_cv5fold{0,1,2,3,4}/best_val_dice.pt \
    --out-dir out
```

- `evaluate.py` prints Dice (RV, MYO, LV, mean) and HD95 of each fold and of the flow ensemble, with the mean and SD over the five folds.
- The per-subject results are written to `$EXP_ROOT/eval/ours_persubj.csv`.
- `infer_pair.py` writes `out/warped.nii.gz` and `out/flow.npz` (voxel units). One checkpoint gives a single-model result. The header of `code/infer/infer_pair.py` lists all options.

## Known Limitations

- Results in the paper were obtained with seed 1234; exact reproduction is not guaranteed because of non-deterministic CUDA operations.
- The details are in [`docs/TRAINING_DETAILS.md`](docs/TRAINING_DETAILS.md).

## Repository Structure

```
code/model              AnisoMamba-Reg (MambaMorphOriAnisoLapSiam in TransMorph.py),
                        losses, generators
code/train              train_cardiac.py
code/preprocess         preprocess_acdc.py
code/eval               evaluate.py (Dice and HD95)
code/infer              infer_pair.py (one ED/ES pair)
splits                  cross-validation splits of the paper (pkl)
docs                    TRAINING_DETAILS.md
figures                 one qualitative figure
licenses                license texts
THIRD_PARTY_NOTICES.md  third-party components and their licenses
CITATION.cff            citation metadata
requirements.txt        package versions of the paper runs
```

## Citation

If you find this code useful, please cite our paper (the manuscript is in preparation, and this entry will be updated on publication):

```bibtex
@misc{lee2026anisomambareg,
  title  = {AnisoMamba-Reg: A Mamba-Based Laplacian Pyramid Network for Unsupervised Deformable Registration of Anisotropic Cardiac Cine MRI},
  author = {Lee, Min Sung and Lee, Hak Jin and Lee, Hye Won and Gahm, Jin Kyu},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

Please also cite ACDC (Bernard et al., 2018) and the works this design builds on (MemWarp, MambaMorph, VoxelMorph, TransMorph).

## License

This code is released under the MIT License, see `LICENSE`. Third-party code and the figure keep their own licenses, see `THIRD_PARTY_NOTICES.md`.

## Acknowledgements

The network design is inspired by MemWarp and MambaMorph. Parts of the code derive from MambaMorph, VoxelMorph, TransMorph and the Swin Transformer segmentation code base, see `THIRD_PARTY_NOTICES.md`.
