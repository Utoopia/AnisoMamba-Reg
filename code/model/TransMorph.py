"""
TransMorph model

Swin-Transformer code retrieved from:
https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation

Original paper:
Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., ... & Guo, B. (2021).
Swin transformer: Hierarchical vision transformer using shifted windows.
arXiv preprint arXiv:2103.14030.

Modified and tested by:
Junyu Chen
jchen245@jhmi.edu
Johns Hopkins University
"""

# The block above is the header of the upstream file (TransMorph, MIT License, Copyright (c) 2021 Junyu Chen), kept verbatim.
# AnisoMamba-Reg model definitions (this file collects the model classes used in the paper).
#
# Provenance
#   * Swin-Transformer / TransMorph building blocks (PatchEmbed, PatchMerging, Conv3dReLU, DecoderBlock, ...):
#     retrieved from https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation and TransMorph
#     (https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration), modified and tested by
#     Junyu Chen, Johns Hopkins University. Original paper: Liu, Z., et al. (2021).
#     "Swin transformer: Hierarchical vision transformer using shifted windows." arXiv:2103.14030.
#   * MambaBlock / MambaMorphOri (the MambaMorph baseline): derived from MambaMorph
#     (https://github.com/Guo-Stone/MambaMorph, MIT License, Copyright (c) 2024 Guo-Stone).
#   * MambaMorphOriAnisoLapSiam, FlowEstHead, PatchMergingAniso and the anisotropic Mamba encoder builder: AnisoMamba-Reg (MIT).
#
# Modified by Min Sung Lee (2026): collected the classes used in the paper, removed unused model variants and options.

import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_, to_3tuple
from torch.distributions.normal import Normal
import torch.nn.functional as nnf
import numpy as np
import configs_TransMorph as configs
import layers

try:
    from mamba import MambaLayer
except ModuleNotFoundError:
    pass


class PatchMerging(nn.Module):
    r"""Patch Merging Layer.
    Args:
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm, reduce_factor=2):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(8 * dim, (8 // reduce_factor) * dim, bias=False)
        self.norm = norm_layer(8 * dim)

    def forward(self, x, H, W, T):
        """
        x: B, H*W*T, C
        """
        B, L, C = x.shape
        assert L == H * W * T, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0 and T % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, T, C)

        # padding
        pad_input = (H % 2 == 1) or (W % 2 == 1) or (T % 2 == 1)
        if pad_input:
            x = nnf.pad(x, (0, 0, 0, T % 2, 0, W % 2, 0, H % 2))

        x0 = x[:, 0::2, 0::2, 0::2, :]  # B H/2 W/2 T/2 C
        x1 = x[:, 1::2, 0::2, 0::2, :]  # B H/2 W/2 T/2 C
        x2 = x[:, 0::2, 1::2, 0::2, :]  # B H/2 W/2 T/2 C
        x3 = x[:, 0::2, 0::2, 1::2, :]  # B H/2 W/2 T/2 C
        x4 = x[:, 1::2, 1::2, 0::2, :]  # B H/2 W/2 T/2 C
        x5 = x[:, 0::2, 1::2, 1::2, :]  # B H/2 W/2 T/2 C
        x6 = x[:, 1::2, 0::2, 1::2, :]  # B H/2 W/2 T/2 C
        x7 = x[:, 1::2, 1::2, 1::2, :]  # B H/2 W/2 T/2 C
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)  # B H/2 W/2 T/2 8*C
        x = x.view(B, -1, 8 * C)  # B H/2*W/2*T/2 8*C

        x = self.norm(x)
        x = self.reduction(x)

        return x


class PatchMergingAniso(nn.Module):
    """Anisotropic Patch Merging: H,W halved; T (Z-axis) preserved.

    Four spatial combinations (8 in PatchMerging), then Linear(4C, 2C).
    Accepts reduce_factor kwarg for API compatibility with FlexScanMambaLayer.
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm, reduce_factor=4):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x, H, W, T):
        B, L, C = x.shape
        assert L == H * W * T, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"H ({H}) and W ({W}) must be even."
        x = x.view(B, H, W, T, C)
        x = torch.cat(
            [
                x[:, 0::2, 0::2, :, :],
                x[:, 1::2, 0::2, :, :],
                x[:, 0::2, 1::2, :, :],
                x[:, 1::2, 1::2, :, :],
            ],
            dim=-1,
        )
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        return self.reduction(x)


class PatchEmbed(nn.Module):
    """Image to Patch Embedding
    Args:
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        patch_size = to_3tuple(patch_size)
        self.patch_size = patch_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """Forward function."""
        # padding
        _, _, H, W, T = x.size()
        if T % self.patch_size[2] != 0:
            x = nnf.pad(x, (0, self.patch_size[2] - T % self.patch_size[2]))
        if W % self.patch_size[1] != 0:
            x = nnf.pad(x, (0, 0, 0, self.patch_size[1] - W % self.patch_size[1]))
        if H % self.patch_size[0] != 0:
            x = nnf.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - H % self.patch_size[0]))
        x = self.proj(x)  # B C Wh Ww Wt
        if self.norm is not None:
            Wh, Ww, Wt = x.size(2), x.size(3), x.size(4)
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2).view(-1, self.embed_dim, Wh, Ww, Wt)

        return x


class SinPositionalEncoding3D(nn.Module):
    def __init__(self, channels):
        """
        :param channels: The last dimension of the tensor you want to apply pos emb to.
        """
        super(SinPositionalEncoding3D, self).__init__()
        channels = int(np.ceil(channels / 6) * 2)
        if channels % 2:
            channels += 1
        self.channels = channels
        self.inv_freq = 1.0 / (10000 ** (torch.arange(0, channels, 2).float() / channels))
        # self.register_buffer('inv_freq', inv_freq)

    def forward(self, tensor):
        """
        :param tensor: A 5d tensor of size (batch_size, x, y, z, ch)
        :return: Positional Encoding Matrix of size (batch_size, x, y, z, ch)
        """
        tensor = tensor.permute(0, 2, 3, 4, 1)
        if len(tensor.shape) != 5:
            raise RuntimeError("The input tensor has to be 5d!")
        batch_size, x, y, z, orig_ch = tensor.shape
        pos_x = torch.arange(x, device=tensor.device).type(self.inv_freq.type())
        pos_y = torch.arange(y, device=tensor.device).type(self.inv_freq.type())
        pos_z = torch.arange(z, device=tensor.device).type(self.inv_freq.type())
        sin_inp_x = torch.einsum("i,j->ij", pos_x, self.inv_freq)
        sin_inp_y = torch.einsum("i,j->ij", pos_y, self.inv_freq)
        sin_inp_z = torch.einsum("i,j->ij", pos_z, self.inv_freq)
        emb_x = torch.cat((sin_inp_x.sin(), sin_inp_x.cos()), dim=-1).unsqueeze(1).unsqueeze(1)
        emb_y = torch.cat((sin_inp_y.sin(), sin_inp_y.cos()), dim=-1).unsqueeze(1)
        emb_z = torch.cat((sin_inp_z.sin(), sin_inp_z.cos()), dim=-1)
        emb = torch.zeros((x, y, z, self.channels * 3), device=tensor.device).type(tensor.type())
        emb[:, :, :, : self.channels] = emb_x
        emb[:, :, :, self.channels : 2 * self.channels] = emb_y
        emb[:, :, :, 2 * self.channels :] = emb_z
        emb = emb[None, :, :, :, :orig_ch].repeat(batch_size, 1, 1, 1, 1)
        return emb.permute(0, 4, 1, 2, 3)


class MambaBlock(nn.Module):
    r"""Swin Transformer
        A PyTorch impl of : `Swin Transformer: Hierarchical Vision Transformer using Shifted Windows`  -
          https://arxiv.org/pdf/2103.14030
    Args:
        img_size (int | tuple(int)): Input image size. Default 224
        patch_size (int | tuple(int)): Patch size. Default: 4
        in_chans (int): Number of input image channels. Default: 3
        embed_dim (int): Patch embedding dimension. Default: 96
        depths (tuple(int)): Depth of each Swin Transformer layer.
        drop_rate (float): Dropout rate. Default: 0
        norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
        ape (bool): If True, add absolute position embedding to the patch embedding. Default: False
        patch_norm (bool): If True, add normalization after patch embedding. Default: True
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False
    """

    def __init__(
        self,
        pretrain_img_size=224,
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        drop_rate=0.0,
        norm_layer=nn.LayerNorm,
        ape=False,
        spe=False,
        rpe=True,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        frozen_stages=-1,
        d_state=16,
        d_conv=4,
        expand=2,
        mamba_depths=None,
        if_flip4scan=False,
    ):
        super().__init__()
        self._mamba_depths = mamba_depths
        self.if_flip4scan = if_flip4scan
        self.pretrain_img_size = pretrain_img_size
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.spe = spe
        self.rpe = rpe
        self.patch_norm = patch_norm
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )

        # absolute position embedding
        if self.ape:
            pretrain_img_size = to_3tuple(self.pretrain_img_size)
            patch_size = to_3tuple(patch_size)
            patches_resolution = [
                pretrain_img_size[0] // patch_size[0],
                pretrain_img_size[1] // patch_size[1],
                pretrain_img_size[2] // patch_size[2],
            ]

            self.absolute_pos_embed = nn.Parameter(
                torch.zeros(
                    1,
                    embed_dim,
                    patches_resolution[0],
                    patches_resolution[1],
                    patches_resolution[2],
                )
            )
            trunc_normal_(self.absolute_pos_embed, std=0.02)
        elif self.spe:
            self.pos_embd = SinPositionalEncoding3D(embed_dim).cuda()
        self.pos_drop = nn.Dropout(p=drop_rate)

        # build layers
        self.layers = nn.ModuleList()
        _mamba_depths = getattr(self, "_mamba_depths", None)
        for i_layer in range(self.num_layers):
            _d = _mamba_depths[i_layer] if _mamba_depths is not None else 1
            if self.if_flip4scan:
                from mamba import FlexScanMambaLayer as _FlexBase

                layer = _FlexBase(
                    dim=int(embed_dim * 2**i_layer),
                    scan_order="THW",
                    scan_order2="TWH",
                    flip_scans=True,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                )
            else:
                layer = MambaLayer(
                    dim=int(embed_dim * 2**i_layer),
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    depth=_d,
                    downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                )
            self.layers.append(layer)

        num_features = [int(embed_dim * 2**i) for i in range(self.num_layers)]
        self.num_features = num_features

        # add a norm layer for each output
        for i_layer in out_indices:
            layer = norm_layer(num_features[i_layer])
            layer_name = f"norm{i_layer}"
            self.add_module(layer_name, layer)

        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        if self.frozen_stages >= 1 and self.ape:
            self.absolute_pos_embed.requires_grad = False

        if self.frozen_stages >= 2:
            self.pos_drop.eval()
            for i in range(0, self.frozen_stages - 1):
                m = self.layers[i]
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def forward(self, x):
        """Forward function."""
        x = self.patch_embed(x)

        Wh, Ww, Wt = x.size(2), x.size(3), x.size(4)

        if self.ape:
            # interpolate the position embedding to the corresponding size
            absolute_pos_embed = nnf.interpolate(
                self.absolute_pos_embed, size=(Wh, Ww, Wt), mode="trilinear"
            )
            x = (x + absolute_pos_embed).flatten(2).transpose(1, 2)  # B Wh*Ww*Wt C
        elif self.spe:
            x = (x + self.pos_embd(x)).flatten(2).transpose(1, 2)
        else:
            x = x.flatten(2).transpose(1, 2)
        x = self.pos_drop(x)

        outs = []
        for i in range(self.num_layers):
            layer = self.layers[i]
            x_out, H, W, T, x, Wh, Ww, Wt = layer(x, Wh, Ww, Wt)
            if i in self.out_indices:
                norm_layer = getattr(self, f"norm{i}")
                x_out = norm_layer(x_out)

                out = (
                    x_out.view(-1, H, W, T, self.num_features[i])
                    .permute(0, 4, 1, 2, 3)
                    .contiguous()
                )
                outs.append(out)
        return outs

    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(MambaBlock, self).train(mode)
        self._freeze_stages()


class Conv3dReLU(nn.Sequential):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        padding=0,
        stride=1,
        use_batchnorm=True,
    ):
        conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        relu = nn.LeakyReLU(inplace=True)
        if not use_batchnorm:
            nm = nn.InstanceNorm3d(out_channels)
        else:
            nm = nn.BatchNorm3d(out_channels)

        super(Conv3dReLU, self).__init__(conv, nm, relu)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        skip_channels=0,
        use_batchnorm=True,
        up_scale=2,
    ):
        super().__init__()
        self.conv1 = Conv3dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.conv2 = Conv3dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.up = nn.Upsample(scale_factor=up_scale, mode="trilinear", align_corners=False)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class RegistrationHead(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
        conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2
        )
        conv3d.weight = nn.Parameter(Normal(0, 1e-5).sample(conv3d.weight.shape))
        conv3d.bias = nn.Parameter(torch.zeros(conv3d.bias.shape))
        super().__init__(conv3d)


class SpatialTransformer(nn.Module):
    """
    N-D Spatial Transformer
    Obtained from https://github.com/voxelmorph/voxelmorph
    """

    def __init__(self, size, mode="bilinear"):
        super().__init__()

        self.mode = mode

        # create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)

        # registering the grid as a buffer cleanly moves it to the GPU, but it also
        # adds it to the state dict. this is annoying since everything in the state dict
        # is included when saving weights to disk, so the model files are way bigger
        # than they need to be. so far, there does not appear to be an elegant solution.
        # see: https://discuss.pytorch.org/t/how-to-register-buffer-without-polluting-state-dict
        self.register_buffer("grid", grid)

    def forward(self, src, flow):
        # new locations
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # move channels dim to last position
        # also not sure why, but the channels need to be reversed
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


class MambaMorphOri(nn.Module):
    def __init__(self, config, if_flip4scan=False):
        """
        MambaMorph Model
        if_flip4scan=True keeps the original structure (patch embedding, merging and decoder unchanged, isotropic)
        and replaces only the single HWT scan of MambaLayer by the Flip4 scan (THW + TWH, each forward and reversed).
        """
        super(MambaMorphOri, self).__init__()
        if_convskip = config.if_convskip
        self.if_convskip = if_convskip
        if_transskip = config.if_transskip
        self.if_transskip = if_transskip
        embed_dim = config.embed_dim
        self.transformer = MambaBlock(
            patch_size=config.patch_size,
            in_chans=config.in_chans,
            embed_dim=config.embed_dim,
            depths=config.depths,
            drop_rate=config.drop_rate,
            ape=config.ape,
            spe=config.spe,
            rpe=config.rpe,
            patch_norm=config.patch_norm,
            out_indices=config.out_indices,
            d_state=config.d_state,
            d_conv=config.d_conv,
            expand=config.expand,
            if_flip4scan=if_flip4scan,
        )

        self.up1 = DecoderBlock(
            embed_dim * 4,
            embed_dim * 2,
            skip_channels=embed_dim * 2 if if_transskip else 0,
            use_batchnorm=False,
        )  # 384, 20, 20, 64
        self.up2 = DecoderBlock(
            embed_dim * 2,
            embed_dim,
            skip_channels=embed_dim if if_transskip else 0,
            use_batchnorm=False,
        )  # 384, 40, 40, 64
        self.up3 = DecoderBlock(
            embed_dim,
            embed_dim // 2,
            skip_channels=embed_dim // 2 if if_convskip else 0,
            use_batchnorm=False,
        )  # 384, 80, 80, 128
        self.up4 = DecoderBlock(
            embed_dim // 2,
            config.reg_head_chan,
            skip_channels=config.reg_head_chan if if_convskip else 0,
            use_batchnorm=False,
        )  # 384, 160, 160, 256
        self.c1 = Conv3dReLU(2, embed_dim // 2, 3, 1, use_batchnorm=False)
        self.c2 = Conv3dReLU(2, config.reg_head_chan, 3, 1, use_batchnorm=False)
        self.reg_head = RegistrationHead(
            in_channels=config.reg_head_chan,
            out_channels=3,
            kernel_size=3,
        )
        self.spatial_trans = SpatialTransformer(config.img_size)
        self.avg_pool = nn.AvgPool3d(3, stride=2, padding=1)
        self.integrate = layers.VecInt(config.img_size, 7)

    def forward(self, source, target, return_pos_flow=True, return_feature=False, **kwargs):

        x = torch.cat([source, target], dim=1)

        if self.if_convskip:
            x_s0 = x.clone()
            x_s1 = self.avg_pool(x)
            f4 = self.c1(x_s1)
            f5 = self.c2(x_s0)
        else:
            f4 = None
            f5 = None

        out_feats = self.transformer(x)

        if self.if_transskip:
            f1 = out_feats[-2]
            f2 = out_feats[-3]
        else:
            f1 = None
            f2 = None

        x = self.up1(out_feats[-1], f1)
        x = self.up2(x, f2)
        x = self.up3(x, f4)
        x = self.up4(x, f5)
        flow = self.reg_head(x)
        pos_flow = self.integrate(flow)
        moved = self.spatial_trans(source, pos_flow)

        ret = {"moved_vol": moved, "preint_flow": flow}
        if return_pos_flow:
            ret["pos_flow"] = pos_flow
        return ret


def _build_cardiac_mamba_block_aniso(layer_cls, config):
    """Encoder blocks of AnisoMamba-Reg: PatchMergingAniso halves H and W and keeps T."""
    embed_dim = config.embed_dim

    class CardiacMambaBlockAniso(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = embed_dim
            self.out_indices = config.out_indices
            self.num_layers = len(config.depths)
            self.ape = config.ape
            self.spe = config.spe

            self.patch_embed = PatchEmbed(
                patch_size=config.patch_size,
                in_chans=config.in_chans,
                embed_dim=embed_dim,
                norm_layer=nn.LayerNorm if config.patch_norm else None,
            )

            if config.spe:
                self.pos_embd = SinPositionalEncoding3D(embed_dim).cuda()
            self.pos_drop = nn.Dropout(p=config.drop_rate)

            self.layers = nn.ModuleList()
            for i in range(self.num_layers):
                ds = PatchMergingAniso if i < self.num_layers - 1 else None
                self.layers.append(
                    layer_cls(
                        dim=int(embed_dim * 2**i),
                        d_state=config.d_state,
                        d_conv=config.d_conv,
                        expand=config.expand,
                        downsample=ds,
                    )
                )

            num_features = [int(embed_dim * 2**i) for i in range(self.num_layers)]
            self.num_features = num_features
            for i in config.out_indices:
                self.add_module(f"norm{i}", nn.LayerNorm(num_features[i]))

        def forward(self, x):
            x = self.patch_embed(x)
            Wh, Ww, Wt = x.size(2), x.size(3), x.size(4)
            if self.spe:
                x = (x + self.pos_embd(x)).flatten(2).transpose(1, 2)
            else:
                x = x.flatten(2).transpose(1, 2)
            x = self.pos_drop(x)

            outs = []
            for i, layer in enumerate(self.layers):
                x_out, H, W, T, x, Wh, Ww, Wt = layer(x, Wh, Ww, Wt)
                if i in self.out_indices:
                    norm = getattr(self, f"norm{i}")
                    x_out = norm(x_out)
                    out = (
                        x_out.view(-1, H, W, T, self.num_features[i])
                        .permute(0, 4, 1, 2, 3)
                        .contiguous()
                    )
                    outs.append(out)
            return outs

    return CardiacMambaBlockAniso()


def _xy_scale(flow, factor):
    """After an anisotropic upsample (H, W x2, Z unchanged) multiply only the x, y components of the flow by factor."""
    return torch.cat([flow[:, :2] * factor, flow[:, 2:3]], dim=1)


class FlowEstHead(nn.Module):
    """Residual velocity of one pyramid level, integrated by VecInt to a displacement.
    With if_direct_disp=True (the direct-displacement ablation) VecInt is skipped and the network output is used as displacement directly (all levels).
    """

    def __init__(self, in_ch, mid_ch, img_size, if_direct_disp=False):
        super().__init__()
        self.if_direct_disp = if_direct_disp
        self.net = nn.Sequential(
            Conv3dReLU(in_ch, mid_ch, 3, 1, use_batchnorm=False),
            nn.Conv3d(mid_ch, 3, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        if not if_direct_disp:
            self.integrate = layers.VecInt(img_size, 7)

    def forward(self, x):
        vel = self.net(x)
        if self.if_direct_disp:
            return vel
        return self.integrate(vel)


class MambaMorphOriAnisoLapSiam(nn.Module):
    """Siamese encoder + Laplacian-pyramid style decoder.

    Encoder: Siamese (shared encoder, sum and difference of the features, 2x channels)
    Decoder: coarse-to-fine pyramid (a residual displacement is accumulated at every level)

    config: MambaMorphCardiacAnisoSiam (in_chans=1, Siamese input)
    """

    def __init__(
        self,
        config,
        scan_order="THW",
        if_nofine=False,
        if_featwarp=False,
        if_multiscan=False,
        if_multiscan4=False,
        if_flip4scan=False,
        if_tri6scan=False,
        fusion_mode="sumdiff",
        shared_encoder=True,
        if_direct_disp=False,
    ):
        """fusion_mode: 'sumdiff' (default, sum/difference fusion) | 'concat' | 'early' (channel-concatenated
        single encoder, no feature warping) | 'sum_only' | 'diff_only' (the last two are not used in the paper).
        """
        super().__init__()
        self.fusion_mode = fusion_mode
        self.d_upsample_factor = config.patch_size[2]
        from mamba import FlexScanMambaLayer as _FlexBase

        class _FlexAniso(_FlexBase):
            def forward(self, x, H, W, T):
                x_out, H_, W_, T_, x_next, Wh, Ww, Wt = super().forward(x, H, W, T)
                if self.downsample is not None:
                    Wt = T
                return x_out, H_, W_, T_, x_next, Wh, Ww, Wt

        self.if_convskip = config.if_convskip
        self.if_transskip = config.if_transskip
        self.if_nofine = if_nofine
        self.if_featwarp = if_featwarp
        embed_dim = config.embed_dim
        img = list(config.img_size)

        if if_multiscan4:
            _so2, _so3, _so4, _flip = "TWH", "HWT", "WHT", False
        elif if_flip4scan:
            _so2, _so3, _so4, _flip = "TWH", None, None, True
        elif if_tri6scan:
            _so2, _so3, _so4, _flip = "HWT", "WHT", None, True
        elif if_multiscan:
            _so2, _so3, _so4, _flip = "TWH", None, None, False
        else:
            _so2, _so3, _so4, _flip = None, None, None, False

        def make_layer(dim, d_state=None, d_conv=None, expand=None, downsample=None):
            return _FlexAniso(
                dim=dim,
                scan_order=scan_order,
                scan_order2=_so2,
                scan_order3=_so3,
                scan_order4=_so4,
                flip_scans=_flip,
                d_state=config.d_state,
                d_conv=config.d_conv,
                expand=config.expand,
                downsample=downsample,
            )

        if fusion_mode == "early":
            assert (
                not if_featwarp
            ), "early fusion has no separate src/tgt features, so FeatWarp (1/8, 1/4) is impossible - use B3 (featwarp off) as the control"
            import copy as _copy2

            config = _copy2.deepcopy(config)
            config.in_chans = 2

        def _build_backbone():
            return _build_cardiac_mamba_block_aniso(make_layer, config)

        self.shared_encoder = shared_encoder
        self.transformer = _build_backbone()
        if not self.shared_encoder:
            self.transformer_tgt = _build_backbone()

        p_hw = config.patch_size[0]
        assert (
            config.patch_size[0] == config.patch_size[1]
        ), "H,W patch_size must match (square patches assumed)"
        up3_hw_scale = p_hw // 2

        cm = 1 if fusion_mode == "early" else 2
        stage_ch = [embed_dim * cm, embed_dim * 2 * cm, embed_dim * 4 * cm]
        self.up1 = DecoderBlock(
            stage_ch[2],
            stage_ch[1],
            skip_channels=stage_ch[1] if self.if_transskip else 0,
            use_batchnorm=False,
            up_scale=(2, 2, 1),
        )
        self.up2 = DecoderBlock(
            stage_ch[1],
            stage_ch[0],
            skip_channels=stage_ch[0] if self.if_transskip else 0,
            use_batchnorm=False,
            up_scale=(2, 2, 1),
        )
        self.up3 = DecoderBlock(
            stage_ch[0],
            embed_dim,
            skip_channels=embed_dim // 2 if self.if_convskip else 0,
            use_batchnorm=False,
            up_scale=(up3_hw_scale, up3_hw_scale, 1),
        )
        self.up_tri_p3 = nn.Upsample(
            scale_factor=(up3_hw_scale, up3_hw_scale, 1), mode="trilinear", align_corners=True
        )
        self._up3_hw_scale = up3_hw_scale
        self.up4 = DecoderBlock(
            embed_dim,
            config.reg_head_chan,
            skip_channels=config.reg_head_chan if self.if_convskip else 0,
            use_batchnorm=False,
            up_scale=(2, 2, 1),
        )
        self.c1 = Conv3dReLU(2, embed_dim // 2, 3, 1, use_batchnorm=False)
        self.c2 = Conv3dReLU(2, config.reg_head_chan, 3, 1, use_batchnorm=False)
        self.avg_pool = nn.AvgPool3d((3, 3, 1), stride=(2, 2, 1), padding=(1, 1, 0))

        self.if_direct_disp = if_direct_disp
        self.fe3 = FlowEstHead(
            stage_ch[2],
            32,
            [img[0] // (4 * p_hw), img[1] // (4 * p_hw), img[2]],
            if_direct_disp=if_direct_disp,
        )
        self.fe2 = FlowEstHead(
            stage_ch[1],
            32,
            [img[0] // (2 * p_hw), img[1] // (2 * p_hw), img[2]],
            if_direct_disp=if_direct_disp,
        )
        self.fe1 = FlowEstHead(
            stage_ch[0], 32, [img[0] // p_hw, img[1] // p_hw, img[2]], if_direct_disp=if_direct_disp
        )
        self.fe0 = FlowEstHead(
            embed_dim, 32, [img[0] // 2, img[1] // 2, img[2]], if_direct_disp=if_direct_disp
        )
        self.reg_head = RegistrationHead(config.reg_head_chan, 3, 3)
        self.integrate = layers.VecInt(config.img_size, 7)

        self.up_tri = nn.Upsample(scale_factor=(2, 2, 1), mode="trilinear", align_corners=True)
        self.spatial_trans = SpatialTransformer(config.img_size)

        if if_featwarp:
            self.fw_stn_8 = SpatialTransformer([img[0] // (2 * p_hw), img[1] // (2 * p_hw), img[2]])
            self.fw_stn_4 = SpatialTransformer([img[0] // p_hw, img[1] // p_hw, img[2]])

    def _decode(self, outs, f4, f5, src_feats=None, tgt_feats=None):
        """Pyramid decoder: outs list (deep to shallow), skip features f4/f5.
        src_feats/tgt_feats: raw per-level source/target encoder features for featwarp."""
        acc3 = self.fe3(outs[-1])

        if self.if_featwarp and src_feats is not None:
            # Warp source encoder skip at 1/8 res using upsampled acc3
            up_acc3 = _xy_scale(self.up_tri(acc3), 2)
            w_es_8 = self.fw_stn_8(src_feats[-2], up_acc3)
            f1 = (
                torch.cat([w_es_8 + tgt_feats[-2], w_es_8 - tgt_feats[-2]], dim=1)
                if self.if_transskip
                else None
            )
        else:
            f1 = outs[-2] if self.if_transskip else None

        x2 = self.up1(outs[-1], f1)
        acc2 = self.fe2(x2) + _xy_scale(self.up_tri(acc3), 2)

        if self.if_featwarp and src_feats is not None:
            # Warp source encoder skip at 1/4 res using upsampled acc2
            up_acc2 = _xy_scale(self.up_tri(acc2), 2)
            w_es_4 = self.fw_stn_4(src_feats[-3], up_acc2)
            f2 = (
                torch.cat([w_es_4 + tgt_feats[-3], w_es_4 - tgt_feats[-3]], dim=1)
                if self.if_transskip
                else None
            )
        else:
            f2 = outs[-3] if self.if_transskip else None

        x1 = self.up2(x2, f2)
        acc1 = self.fe1(x1) + _xy_scale(self.up_tri(acc2), 2)
        x0 = self.up3(x1, f4)
        acc0 = self.fe0(x0) + _xy_scale(self.up_tri_p3(acc1), self._up3_hw_scale)
        xf = self.up4(x0, f5)
        vel_full = torch.tanh(self.reg_head(xf))
        pyramid_corr = _xy_scale(self.up_tri(acc0), 2)
        if self.if_nofine:
            pos_flow = vel_full + pyramid_corr
        else:
            pos_flow = self.integrate(vel_full) + pyramid_corr
        return vel_full, pos_flow, [acc3, acc2, acc1, acc0]

    def forward(self, source, target, return_pos_flow=True, return_feature=False, bidir=False):
        """bidir=True: one encoder pass, the decoder is shared by the forward and backward direction."""
        B = source.shape[0]
        x_cat = torch.cat([source, target], dim=1)
        if self.if_convskip:
            f4 = self.c1(self.avg_pool(x_cat))
            f5 = self.c2(x_cat)
            if bidir:
                x_cat_bwd = torch.cat([target, source], dim=1)
                f4_bwd = self.c1(self.avg_pool(x_cat_bwd))
                f5_bwd = self.c2(x_cat_bwd)
            else:
                f4_bwd = f5_bwd = None
        else:
            f4 = f5 = f4_bwd = f5_bwd = None

        if self.fusion_mode == "early":
            x_cat = torch.cat([source, target], dim=1)  # (B, 2, H, W, D)
            outs_raw = self.transformer(x_cat)
            if self.d_upsample_factor > 1:
                outs_raw = [
                    nnf.interpolate(
                        f,
                        scale_factor=(1, 1, self.d_upsample_factor),
                        mode="trilinear",
                        align_corners=True,
                    )
                    for f in outs_raw
                ]
            outs_fwd = outs_raw
            if bidir:
                x_cat_bwd = torch.cat([target, source], dim=1)
                outs_raw_bwd = self.transformer(x_cat_bwd)
                if self.d_upsample_factor > 1:
                    outs_raw_bwd = [
                        nnf.interpolate(
                            f,
                            scale_factor=(1, 1, self.d_upsample_factor),
                            mode="trilinear",
                            align_corners=True,
                        )
                        for f in outs_raw_bwd
                    ]
                outs_bwd = outs_raw_bwd
            else:
                outs_bwd = []
            vel_full, pos_flow, multi = self._decode(outs_fwd, f4, f5)
            moved = self.spatial_trans(source, pos_flow)
            ret = {
                "moved_vol": moved,
                "preint_flow": vel_full,
                "pos_flow": pos_flow,
                "multi_flows": multi,
            }
            if bidir:
                vel_bwd, pos_bwd, _ = self._decode(outs_bwd, f4_bwd, f5_bwd)
                ret["preint_flow_bwd"] = vel_bwd
                ret["pos_flow_bwd"] = pos_bwd
                ret["moved_vol_bwd"] = self.spatial_trans(target, pos_bwd)
            return ret

        if self.shared_encoder:
            x_pair = torch.cat([source, target], dim=0)  # (2B, 1, H, W, D)
            outs_raw_pair = self.transformer(x_pair)
            outs_raw = outs_raw_pair
        else:
            outs_src = self.transformer(source)
            outs_tgt = self.transformer_tgt(target)
            B_ = source.shape[0]
            outs_raw = [torch.cat([s, t], dim=0) for s, t in zip(outs_src, outs_tgt)]
        if self.d_upsample_factor > 1:
            outs_raw = [
                nnf.interpolate(
                    f,
                    scale_factor=(1, 1, self.d_upsample_factor),
                    mode="trilinear",
                    align_corners=True,
                )
                for f in outs_raw
            ]
        outs_fwd, outs_bwd = [], []
        src_feats, tgt_feats = ([], []) if self.if_featwarp else (None, None)
        for feat in outs_raw:
            e_s, e_t = feat[:B], feat[B:]
            fwd_sum, fwd_diff = e_s + e_t, e_s - e_t
            bwd_sum, bwd_diff = e_s + e_t, e_t - e_s
            if self.fusion_mode == "sumdiff":
                outs_fwd.append(torch.cat([fwd_sum, fwd_diff], dim=1))
                bwd_pair = (bwd_sum, bwd_diff)
            elif self.fusion_mode == "concat":
                outs_fwd.append(torch.cat([e_s, e_t], dim=1))
                bwd_pair = (e_t, e_s)
            elif self.fusion_mode == "sum_only":
                outs_fwd.append(torch.cat([fwd_sum, fwd_sum], dim=1))
                bwd_pair = (bwd_sum, bwd_sum)
            elif self.fusion_mode == "diff_only":
                outs_fwd.append(torch.cat([fwd_diff, fwd_diff], dim=1))
                bwd_pair = (bwd_diff, bwd_diff)
            else:
                raise ValueError(f"unknown fusion_mode: {self.fusion_mode}")
            if self.if_featwarp:
                src_feats.append(e_s)
                tgt_feats.append(e_t)
            if bidir:
                outs_bwd.append(torch.cat(list(bwd_pair), dim=1))

        vel_full, pos_flow, multi = self._decode(
            outs_fwd, f4, f5, src_feats=src_feats, tgt_feats=tgt_feats
        )
        moved = self.spatial_trans(source, pos_flow)
        ret = {
            "moved_vol": moved,
            "preint_flow": vel_full,
            "pos_flow": pos_flow,
            "multi_flows": multi,
        }

        if bidir:
            # backward: target to source, so moving=target(e_t), fixed=source(e_s)
            vel_bwd, pos_bwd, _ = self._decode(
                outs_bwd, f4_bwd, f5_bwd, src_feats=tgt_feats, tgt_feats=src_feats
            )
            ret["preint_flow_bwd"] = vel_bwd
            ret["pos_flow_bwd"] = pos_bwd
            ret["moved_vol_bwd"] = self.spatial_trans(target, pos_bwd)

        return ret


CONFIGS = {
    "MambaMorphCardiac": configs.get_3DReg_config_cardiac(),
    "MambaMorphCardiacAnisoSiam": configs.get_3DReg_config_cardiac_aniso_siam(),
}
