"""
Junyu Chen
Johns Hopkins Unversity
jchen245@jhmi.edu
"""

# The block above is the header of the upstream file (TransMorph, MIT License, Copyright (c) 2021 Junyu Chen), kept verbatim.
# Config style follows TransMorph (Junyu Chen, Johns Hopkins University) and MambaMorph
# (https://github.com/Guo-Stone/MambaMorph, MIT License, Copyright (c) 2024 Guo-Stone).
# Modified by Min Sung Lee (2026): kept only the configurations used in the paper.
import ml_collections

"""
********************************************************
                   Swin Transformer
********************************************************
if_transskip (bool): Enable skip connections from Transformer Blocks
if_convskip (bool): Enable skip connections from Convolutional Blocks
patch_size (int | tuple(int)): Patch size. Default: 4
in_chans (int): Number of input image channels. Default: 2 (for moving and fixed images)
embed_dim (int): Patch embedding dimension. Default: 96
depths (tuple(int)): Depth of each Swin Transformer layer.
num_heads (tuple(int)): Number of attention heads in different layers.
window_size (tuple(int)): Image size should be divisible by window size, 
                     e.g., if image has a size of (160, 192, 224), then the window size can be (5, 6, 7)
mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4
pat_merg_rf (int): Embed_dim reduction factor in patch merging, e.g., N*C->N/4*C if set to four. Default: 4. 
qkv_bias (bool): If True, add a learnable bias to query, key, value. Default: True
drop_rate (float): Dropout rate. Default: 0
drop_path_rate (float): Stochastic depth rate. Default: 0.1
ape (bool): Enable learnable position embedding. Default: False
spe (bool): Enable sinusoidal position embedding. Default: False
rpe (bool): Enable relative position embedding. Default: True
patch_norm (bool): If True, add normalization after patch embedding. Default: True
use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False 
                       (Carried over from Swin Transformer, it is not needed)
out_indices (tuple(int)): Indices of Transformer blocks to output features. Default: (0, 1, 2, 3)
reg_head_chan (int): Number of channels in the registration head (i.e., the final convolutional layer) 
img_size (int | tuple(int)): Input image size, e.g., (160, 192, 224)
"""


def get_3DReg_config_cardiac():
    """MambaMorph baseline config for cardiac volumes of size (128, 128, 16).
    Based on the original get_3DMambaMorph_config; only img_size differs.
    """
    config = ml_collections.ConfigDict()
    config.if_transskip = True
    config.if_convskip = True
    config.patch_size = 4
    config.in_chans = 2
    config.embed_dim = 96
    config.depths = (2, 2, 4)
    config.drop_rate = 0
    config.ape = False
    config.spe = True
    config.rpe = False
    config.patch_norm = True
    config.out_indices = (0, 1, 2)
    config.reg_head_chan = 16
    config.img_size = (128, 128, 16)
    config.d_state = 16
    config.d_conv = 4
    config.expand = 2
    return config


def get_3DReg_config_cardiac_aniso_siam():
    """AnisoMamba-Reg: Siamese encoder, in_chans=1 (each image is encoded independently, features are fused by sum/difference)."""
    config = ml_collections.ConfigDict()
    config.if_transskip = True
    config.if_convskip = True
    config.patch_size = (4, 4, 1)
    config.in_chans = 1
    config.embed_dim = 96
    config.depths = (2, 2, 4)
    config.drop_rate = 0
    config.ape = False
    config.spe = True
    config.rpe = False
    config.patch_norm = True
    config.out_indices = (0, 1, 2)
    config.reg_head_chan = 16
    config.img_size = (128, 128, 16)
    config.d_state = 16
    config.d_conv = 4
    config.expand = 2
    return config
