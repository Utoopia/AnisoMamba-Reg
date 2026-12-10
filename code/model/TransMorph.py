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
#   * Swin-Transformer / TransMorph building blocks (PatchEmbed, Conv3dReLU, DecoderBlock, ...):
#     retrieved from https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation and TransMorph
#     (https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration), modified and tested by
#     Junyu Chen, Johns Hopkins University. Original paper: Liu, Z., et al. (2021).
#     "Swin transformer: Hierarchical vision transformer using shifted windows." arXiv:2103.14030.
#   * Model structure and decoder blocks follow MambaMorph
#     (https://github.com/Guo-Stone/MambaMorph, MIT License, Copyright (c) 2024 Guo-Stone).
#   * MambaMorphOriAnisoLapSiam, FlowEstHead, PatchMergingAniso and the anisotropic Mamba encoder builder: AnisoMamba-Reg (MIT).
#
# Modified by Min Sung Lee (2026): collected the classes used in the paper, removed unused model variants and options,
# removed the MambaMorph baseline classes, added warping of the moving image in the 1/2-resolution convolutional skip.

import torch
import torch.nn as nn
from timm.models.layers import to_3tuple
from torch.distributions.normal import Normal
import torch.nn.functional as nnf
import numpy as np
import configs_TransMorph as configs
import layers


class PatchMergingAniso(nn.Module):
    """Anisotropic Patch Merging: H,W halved; T (Z-axis) preserved.

    Four spatial combinations, then Linear(4C, 2C).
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
    """Residual velocity of one pyramid level, integrated by VecInt to a displacement."""

    def __init__(self, in_ch, mid_ch, img_size):
        super().__init__()
        self.net = nn.Sequential(
            Conv3dReLU(in_ch, mid_ch, 3, 1, use_batchnorm=False),
            nn.Conv3d(mid_ch, 3, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.integrate = layers.VecInt(img_size, 7)

    def forward(self, x):
        return self.integrate(self.net(x))


class MambaMorphOriAnisoLapSiam(nn.Module):
    """Siamese encoder + Laplacian-pyramid style decoder.

    Encoder: Siamese (shared encoder, sum and difference of the features, 2x channels), Flip4 scan
             (THW and TWH, each forward and reversed, one Mamba module per stage)
    Decoder: coarse-to-fine pyramid (a residual displacement is accumulated at every level), feature warping of
             the moving encoder features at 1/8 and 1/4 resolution, warping of the pooled moving image in the
             1/2-resolution convolutional skip

    config: MambaMorphCardiacAnisoSiam (in_chans=1, Siamese input, patch size (4, 4, 1))
    scan_order, if_featwarp, if_flip4scan: only the configuration of the paper is supported
    (scan_order="THW", if_featwarp=True, if_flip4scan=True); they are kept for the command-line interface.
    """

    def __init__(self, config, scan_order="THW", if_featwarp=True, if_flip4scan=True):
        super().__init__()
        assert (
            scan_order == "THW" and if_featwarp and if_flip4scan
        ), "only the configuration of the paper is supported: --scan-order THW --featwarp --flip4scan"
        assert tuple(config.patch_size) == (4, 4, 1), "patch size (4, 4, 1) expected"
        assert config.if_convskip and config.if_transskip
        from mamba import FlexScanMambaLayer as _FlexBase

        class _FlexAniso(_FlexBase):
            def forward(self, x, H, W, T):
                x_out, H_, W_, T_, x_next, Wh, Ww, Wt = super().forward(x, H, W, T)
                if self.downsample is not None:
                    Wt = T
                return x_out, H_, W_, T_, x_next, Wh, Ww, Wt

        embed_dim = config.embed_dim
        img = list(config.img_size)

        def make_layer(dim, d_state=None, d_conv=None, expand=None, downsample=None):
            return _FlexAniso(
                dim=dim,
                scan_order="THW",
                scan_order2="TWH",
                flip_scans=True,
                d_state=config.d_state,
                d_conv=config.d_conv,
                expand=config.expand,
                downsample=downsample,
            )

        self.transformer = _build_cardiac_mamba_block_aniso(make_layer, config)

        p_hw = config.patch_size[0]
        up3_hw_scale = p_hw // 2

        stage_ch = [embed_dim * 2, embed_dim * 4, embed_dim * 8]
        self.up1 = DecoderBlock(
            stage_ch[2],
            stage_ch[1],
            skip_channels=stage_ch[1],
            use_batchnorm=False,
            up_scale=(2, 2, 1),
        )
        self.up2 = DecoderBlock(
            stage_ch[1],
            stage_ch[0],
            skip_channels=stage_ch[0],
            use_batchnorm=False,
            up_scale=(2, 2, 1),
        )
        self.up3 = DecoderBlock(
            stage_ch[0],
            embed_dim,
            skip_channels=embed_dim // 2,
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
            skip_channels=config.reg_head_chan,
            use_batchnorm=False,
            up_scale=(2, 2, 1),
        )
        self.c1 = Conv3dReLU(2, embed_dim // 2, 3, 1, use_batchnorm=False)
        self.c2 = Conv3dReLU(2, config.reg_head_chan, 3, 1, use_batchnorm=False)
        self.avg_pool = nn.AvgPool3d((3, 3, 1), stride=(2, 2, 1), padding=(1, 1, 0))

        self.fe3 = FlowEstHead(
            stage_ch[2], 32, [img[0] // (4 * p_hw), img[1] // (4 * p_hw), img[2]]
        )
        self.fe2 = FlowEstHead(
            stage_ch[1], 32, [img[0] // (2 * p_hw), img[1] // (2 * p_hw), img[2]]
        )
        self.fe1 = FlowEstHead(stage_ch[0], 32, [img[0] // p_hw, img[1] // p_hw, img[2]])
        self.fe0 = FlowEstHead(embed_dim, 32, [img[0] // 2, img[1] // 2, img[2]])
        self.reg_head = RegistrationHead(config.reg_head_chan, 3, 3)
        self.integrate = layers.VecInt(config.img_size, 7)

        self.up_tri = nn.Upsample(scale_factor=(2, 2, 1), mode="trilinear", align_corners=True)
        self.spatial_trans = SpatialTransformer(config.img_size)

        # Feature warping of the source encoder skips at 1/8 and 1/4 res
        self.fw_stn_8 = SpatialTransformer([img[0] // (2 * p_hw), img[1] // (2 * p_hw), img[2]])
        self.fw_stn_4 = SpatialTransformer([img[0] // p_hw, img[1] // p_hw, img[2]])
        # Warping of the pooled source image in the convolutional skip at 1/2 res
        self.sw_stn_2 = SpatialTransformer([img[0] // 2, img[1] // 2, img[2]])

    def _decode(self, outs, mv, fx, src_feats, tgt_feats):
        """Pyramid decoder: outs list (deep to shallow), moving/fixed images mv/fx.
        src_feats/tgt_feats: raw per-level source/target encoder features for featwarp."""
        acc3 = self.fe3(outs[-1])

        # Warp source encoder skip at 1/8 res using upsampled acc3
        up_acc3 = _xy_scale(self.up_tri(acc3), 2)
        w_es_8 = self.fw_stn_8(src_feats[-2], up_acc3)
        f1 = torch.cat([w_es_8 + tgt_feats[-2], w_es_8 - tgt_feats[-2]], dim=1)
        x2 = self.up1(outs[-1], f1)
        acc2 = self.fe2(x2) + _xy_scale(self.up_tri(acc3), 2)

        # Warp source encoder skip at 1/4 res using upsampled acc2
        up_acc2 = _xy_scale(self.up_tri(acc2), 2)
        w_es_4 = self.fw_stn_4(src_feats[-3], up_acc2)
        f2 = torch.cat([w_es_4 + tgt_feats[-3], w_es_4 - tgt_feats[-3]], dim=1)
        x1 = self.up2(x2, f2)
        acc1 = self.fe1(x1) + _xy_scale(self.up_tri(acc2), 2)

        # Convolutional skip at 1/2 res: pool both images, warp only the source image using upsampled acc1
        up_acc1 = _xy_scale(self.up_tri_p3(acc1), self._up3_hw_scale)
        mv2, fx2 = self.avg_pool(mv), self.avg_pool(fx)
        f4 = self.c1(torch.cat([self.sw_stn_2(mv2, up_acc1), fx2], dim=1))
        x0 = self.up3(x1, f4)
        acc0 = self.fe0(x0) + up_acc1

        # Full-resolution convolutional skip (not warped) and final velocity
        f5 = self.c2(torch.cat([mv, fx], dim=1))
        xf = self.up4(x0, f5)
        vel_full = torch.tanh(self.reg_head(xf))
        pyramid_corr = _xy_scale(self.up_tri(acc0), 2)
        pos_flow = self.integrate(vel_full) + pyramid_corr
        return vel_full, pos_flow, [acc3, acc2, acc1, acc0]

    def forward(self, source, target, return_pos_flow=True, return_feature=False):
        B = source.shape[0]
        x_pair = torch.cat([source, target], dim=0)  # (2B, 1, H, W, D), shared encoder
        outs_raw = self.transformer(x_pair)
        outs_fwd, src_feats, tgt_feats = [], [], []
        for feat in outs_raw:
            e_s, e_t = feat[:B], feat[B:]
            outs_fwd.append(torch.cat([e_s + e_t, e_s - e_t], dim=1))
            src_feats.append(e_s)
            tgt_feats.append(e_t)

        vel_full, pos_flow, multi = self._decode(outs_fwd, source, target, src_feats, tgt_feats)
        moved = self.spatial_trans(source, pos_flow)
        return {
            "moved_vol": moved,
            "preint_flow": vel_full,
            "pos_flow": pos_flow,
            "multi_flows": multi,
        }


CONFIGS = {
    "MambaMorphCardiacAnisoSiam": configs.get_3DReg_config_cardiac_aniso_siam(),
}
