"""
Loss functions used in training: local NCC and the gradient regularizer.

NCC and Grad follow the VoxelMorph implementation (https://github.com/voxelmorph/voxelmorph, Apache License 2.0,
Copyright 2020 Adrian V. Dalca, as stated in the VoxelMorph script headers) as distributed in MambaMorph
(https://github.com/Guo-Stone/MambaMorph, MIT License, Copyright (c) 2024 Guo-Stone).

Modified by Min Sung Lee (2026): removed the loss functions that are not used in the paper."""

import torch
import torch.nn.functional as F
import numpy as np
import math


class NCC:
    """
    Local (over window) normalized cross correlation loss.
    """

    def __init__(self, win=None):
        self.win = win

    def loss(self, y_true, y_pred, weight=None, return_per_loss=False, mask=None):
        """
        mask: (B, 1, H, W, D) float, 1=foreground, 0=background.
              NCC is computed in the foreground only; None uses the whole volume.
        """
        Ii = y_true
        Ji = y_pred

        # get dimension of volume
        # assumes Ii, Ji are sized [batch_size, *vol_shape, nb_feats]
        ndims = len(list(Ii.size())) - 2
        assert ndims in [1, 2, 3], "volumes should be 1 to 3 dimensions. found: %d" % ndims

        # set window size
        win = [9] * ndims if self.win is None else self.win

        # compute filters
        sum_filt = torch.ones([1, 1, *win]).to("cuda")

        pad_no = math.floor(win[0] / 2)

        if ndims == 1:
            stride = 1
            padding = pad_no
        elif ndims == 2:
            stride = (1, 1)
            padding = (pad_no, pad_no)
        else:
            stride = (1, 1, 1)
            padding = (pad_no, pad_no, pad_no)

        # get convolution function
        conv_fn = getattr(F, "conv%dd" % ndims)

        # compute CC squares
        I2 = Ii * Ii
        J2 = Ji * Ji
        IJ = Ii * Ji

        I_sum = conv_fn(Ii, sum_filt, stride=stride, padding=padding)
        J_sum = conv_fn(Ji, sum_filt, stride=stride, padding=padding)
        I2_sum = conv_fn(I2, sum_filt, stride=stride, padding=padding)
        J2_sum = conv_fn(J2, sum_filt, stride=stride, padding=padding)
        IJ_sum = conv_fn(IJ, sum_filt, stride=stride, padding=padding)

        win_size = np.prod(win)
        u_I = I_sum / win_size
        u_J = J_sum / win_size

        cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
        I_var = I2_sum - 2 * u_I * I_sum + u_I * u_I * win_size
        J_var = J2_sum - 2 * u_J * J_sum + u_J * u_J * win_size

        I_var = I_var.clamp(min=0)
        J_var = J_var.clamp(min=0)
        cc = cross * cross / (I_var * J_var + 1e-5)
        cc = cc.clamp(0, 1)  # NCC is a squared correlation, so it lies in [0, 1]

        if mask is not None:
            cc = cc * mask
            return -(cc.sum() / mask.sum().clamp(min=1.0))

        if weight is not None:
            B = len(cc)
            assert len(weight) == B, "The length of data weights must be equal to the batch value."
            assert 0.99 < weight.sum().item() < 1.1, "The weights of data must sum to 1."
            weighted_loss = torch.tensor(0.0, device=cc.device)
            per_loss = torch.zeros([B], dtype=torch.float32, device=cc.device)
            for idx in range(B):
                item_loss = -torch.mean(cc[idx])
                weighted_loss += item_loss * weight[idx]
                per_loss[idx] = item_loss
            if return_per_loss:
                return weighted_loss, per_loss
            else:
                return weighted_loss
        else:
            return -torch.mean(cc)


class Grad:
    """
    N-D gradient loss.
    """

    def __init__(self, penalty="l1", loss_mult=None):
        self.penalty = penalty
        self.loss_mult = loss_mult

    def _diffs(self, y):
        vol_shape = [n for n in y.shape][2:]
        ndims = len(vol_shape)

        df = [None] * ndims
        for i in range(ndims):
            d = i + 2
            # permute dimensions
            r = [d, *range(0, d), *range(d + 1, ndims + 2)]
            y = y.permute(r)
            dfi = y[1:, ...] - y[:-1, ...]

            # permute back
            # note: this might not be necessary for this loss specifically,
            # since the results are just summed over anyway.
            r = [*range(d - 1, d + 1), *reversed(range(1, d - 1)), 0, *range(d + 1, ndims + 2)]
            df[i] = dfi.permute(r)

        return df

    def loss(self, _, y_pred, weight=None, return_per_loss=False, ignore_label=None):
        if self.penalty == "l1":
            dif = [torch.abs(f) for f in self._diffs(y_pred)]
        else:
            assert self.penalty == "l2", "penalty can only be l1 or l2. Got: %s" % self.penalty
            dif = [f * f for f in self._diffs(y_pred)]
        df = [torch.mean(torch.flatten(f, start_dim=1), dim=-1) for f in dif]
        grad = sum(df) / len(df)

        if self.loss_mult is not None:
            grad *= self.loss_mult

        if weight is not None:
            B = len(grad)
            assert len(weight) == B, "The length of data weights must be equal to the batch value."
            assert 0.99 < weight.sum().item() < 1.1, "The weights of data must sum to 1."
            weighted_loss = torch.tensor(0.0, device=grad.device)
            per_loss = torch.zeros([B], dtype=torch.float32, device=grad.device)
            for idx in range(B):
                weighted_loss += grad[idx] * weight[idx]
                per_loss[idx] = grad[idx]
            if return_per_loss:
                return weighted_loss, per_loss
            else:
                return weighted_loss
        else:
            return grad.mean()
