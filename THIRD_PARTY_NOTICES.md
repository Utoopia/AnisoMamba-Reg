# Third-party notices

AnisoMamba-Reg is released under the MIT License (see `LICENSE`, Copyright (c) 2026 Min Sung Lee), except for the figure in `figures/` (see the last row of the table below). Parts of this repository are derived
from the projects below. The license texts are in `licenses/`. The upstream copyright and attribution headers of derived files are kept; files that
were changed carry a "Modified by Min Sung Lee" line.

## Code and figure included in this repository

| Component | Where it is used | Source | License | Checked against |
|---|---|---|---|---|
| MambaMorph | `code/model/layers.py` (copy of the upstream file, reformatted with black, unused parts removed), `generators.py` (`minmax_norm`, from `utils.py` of MambaMorph; the other functions of `utils.py` were removed), `mamba.py` (`FlexScanMambaLayer`, derived from `MambaLayer`), `TransMorph.py` (model structure and decoder blocks), `train_cardiac.py` (based on `train_cross.py`) | https://github.com/Guo-Stone/MambaMorph | MIT, Copyright (c) 2024 Guo-Stone (`licenses/MIT-MambaMorph.txt`) | `LICENSE` file of a local clone |
| VoxelMorph | NCC / Grad losses (`losses.py`), spatial transformer / VecInt layers (`layers.py`, unused parts removed), data generators (`generators.py`), structure of the training script; also a pip dependency that is imported but not redistributed (`voxelmorph==0.2`) | https://github.com/voxelmorph/voxelmorph | Apache-2.0 (`licenses/Apache-2.0.txt`); the VoxelMorph script headers state "Copyright 2020 Adrian V. Dalca"; no NOTICE file in the repository | `LICENSE.md` of a local clone |
| TransMorph | `code/model/TransMorph.py` (`PatchEmbed`, `Conv3dReLU`, `DecoderBlock`, `RegistrationHead`, `SpatialTransformer`, `SinPositionalEncoding3D`, ...) and `configs_TransMorph.py`; the upstream file headers ("Modified and tested by Junyu Chen ... Johns Hopkins University", with the contact address) are kept verbatim at the top of both files | https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration | MIT, Copyright (c) 2021 Junyu Chen (`licenses/MIT-TransMorph.txt`) | `LICENSE` file of the upstream repository (read online on 2026-11-11, branch `main`; no local clone) |
| Swin Transformer (semantic segmentation code base) | Swin building blocks that TransMorph and `TransMorph.py` are based on (see the header of `TransMorph.py`) | https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation | Apache-2.0; the `LICENSE` file starts with "Copyright 2020 The MMSegmentation Authors. All rights reserved." (text: `licenses/Apache-2.0.txt`) | `LICENSE` file of the upstream repository (read online on 2026-11-11, branch `main`; no local clone) |
| Figure `figures/qualitative_patient102_ensemble.png` | README, section Qualitative Results | Derived from ACDC data (patient102), https://www.creatis.insa-lyon.fr/Challenge/acdc/ | CC BY-NC-SA 4.0 (ShareAlike), not MIT; legal code: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode | `LICENSE_TERMS.md` of the ACDC download |

`docs/TRAINING_DETAILS.md` is a note of the authors (MIT, this repository).

## Dependencies that are imported but not redistributed

mamba-ssm 2.2.4, timm, einops, ml-collections, PyTorch, NumPy, SciPy, pandas, nibabel, SimpleITK, scikit-image, matplotlib, neurite, pystrum and
voxelmorph are installed with pip (`requirements.txt`); see the respective packages for their licenses.

## Data (not included)

* ACDC (Bernard et al., IEEE Trans. Med. Imaging 37(11), 2018, doi:10.1109/TMI.2018.2837502): CC BY-NC-SA 4.0, free for strictly non-commercial scientific research only (`LICENSE_TERMS.md` of the dataset download);
  the citation is mandatory.
