#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time: 2025/8/5 16:20
# @Author: laxiojustmoveon

import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_attn(q, k, x, EPS=1e-7):
    l1, d1 = q.shape[-2:]
    l2, d2 = x.shape[-2:]
    k = k.transpose(-2, -1)
    if l1 * d1 * l2 + l1 * l2 * d2 <= d2 * l2 * d1 + d2 * d1 * l1:
        q = q @ k
        q = q / (q.sum(dim=-1, keepdim=True) + EPS)
        x = q @ x
    else:
        x = q @ (k @ x)
        q = q @ k.sum(dim=-1, keepdim=True) + EPS
        x = x / q
    return x

class BlockMaskedConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer('mask', self.weight.data.clone())
        _, _, kH, kW = self.weight.size()
        self.mask.fill_(1)
        self.mask[:, :, 1:-1, 1:-1] = 0

    def forward(self, x):
        self.weight.data *= self.mask
        return super().forward(x)

class MultiheadAttetion(nn.Module):
    def __init__(self, convDim, numHeads, patchSize, qkScale=None, qkvBias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.convDim = convDim
        self.numHeads = numHeads
        self.patchSize = patchSize
        self.relu = nn.ReLU()
        self.register_buffer('one', None)
        self.qkv = nn.Conv2d(self.convDim, self.convDim * 3, 1, 1, 0)
        self.proj = nn.Conv2d(self.convDim, self.convDim, 3, 1, 1)

    def forward(self, x, mask=None, padsize=0):
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, self.convDim, H, W).transpose(0, 1)
        q, k, x = qkv[0], qkv[1], qkv[2]
        del qkv
        q, k = self.relu(q), self.relu(k)
        q = F.unfold(q, self.patchSize, padding=(self.patchSize - 1) // 2, stride=1)  # [B, numHead, headDim, H, W]
        k = F.unfold(k, self.patchSize, padding=(self.patchSize - 1) // 2, stride=1)
        x = x.view(B, C, H * W)
        if q.shape[1] % self.numHeads != 0:
            padsize = (q.shape[1] // self.numHeads + 1) * self.numHeads - q.shape[1]
            q = F.pad(q, [0, 0, 0, padsize], mode='replicate')
            k = F.pad(k, [0, 0, 0, padsize], mode='replicate')
            x = F.pad(x, [0, 0, 0, padsize], mode='replicate')
        q = q.view(B, self.numHeads, -1, H * W).transpose(-1, -2)
        k = k.view(B, self.numHeads, -1, H * W).transpose(-1, -2)
        x = x.view(B, self.numHeads, -1, H * W).transpose(-1, -2)
        x = linear_attn(q, k, x)
        x = x.transpose(-1, -2).contiguous().view(B, -1, H * W)
        if padsize != 0:
            x = x[:, :-padsize, :]
        x = x.view(B, C, H, W)
        x = self.proj(x)
        return x

    def flops(self, x):
        B, C, H, W = x.shape
        d1 = C * self.patchSize ** 2  # for q and k
        l1 = H * W
        d2 = C
        flops = 0
        flops += l1 * C * 3 * C
        flops += min(l1 * d1 * l1 + l1 * l1 * d2, l1 * d1 * d2 + d1 * l1 * d2)
        flops += l1 * C * 9 * C  #
        return flops


class speMultiAttn(nn.Module):
    def __init__(self, convDim, numHeads=8, poolSize=4, ksize=9) -> None:
        super().__init__()
        self.numHeads = numHeads
        self.convDim = convDim
        self.poolSize = poolSize
        self.avepool = nn.AdaptiveAvgPool2d(self.poolSize)
        self.relu = nn.ReLU()
        self.q = nn.Linear(self.poolSize ** 2, self.poolSize ** 2 * self.numHeads)
        self.k = nn.Linear(self.poolSize ** 2, self.poolSize ** 2 * self.numHeads)
        self.v = nn.Conv2d(self.convDim, self.convDim, 1, 1, 0)
        self.proj = nn.Conv2d(self.convDim, self.convDim, ksize, 1, (ksize - 1) // 2, groups=self.convDim)

    def forward(self, x, padsize=0):
        B, C, H, W = x.shape
        q = self.avepool(x)
        q = q.view(B, C, -1)
        q = self.q(q)
        k = self.avepool(x)
        k = k.view(B, C, -1)
        k = self.k(k)
        x = self.v(x)
        q = self.relu(q).view(B, C, self.numHeads, -1)
        k = self.relu(k).view(B, C, self.numHeads, -1)

        x = x.view(B, C, -1)
        if x.shape[2] % self.numHeads != 0:
            padsize = (x.shape[2] // self.numHeads + 1) * self.numHeads - x.shape[2]
            x = F.pad(x, [0, padsize, 0, 0], mode='replicate')
        x = x.view(B, C, self.numHeads, -1)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        x = x.transpose(1, 2)
        x = linear_attn(q, k, x)
        x = x.transpose(1, 2).contiguous().view(B, C, -1)
        if padsize:
            x = x[:, :, :-padsize]
        x = x.view(B, C, H, W)
        x = self.proj(x)
        return x


class spaTransBlock(nn.Module):
    def __init__(self, convDim):
        super().__init__()
        self.multiAttn = MultiheadAttetion(convDim, 8, 1)
        self.ffn = nn.Sequential(
            nn.Conv2d(convDim, convDim, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(convDim, convDim, 3, 1, 1, groups=convDim),
            nn.GELU(),
            nn.Conv2d(convDim, convDim, 1, 1, 0),
        )
        self.reweight = nn.Parameter(torch.zeros(1)) if False else 1

    def forward(self, x):
        x = x + self.multiAttn(x) * self.reweight
        x = x + self.ffn(x) * self.reweight
        return x


class speTransBlock(nn.Module):
    def __init__(self, convDim):
        super().__init__()
        self.multiattn = speMultiAttn(convDim)
        self.ffn = nn.Sequential(
            nn.Conv2d(convDim, convDim, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(convDim, convDim, 3, 1, 1, groups=convDim),
            nn.GELU(),
            nn.Conv2d(convDim, convDim, 1, 1, 0),
        )
        self.reweight = nn.Parameter(torch.zeros(1)) if False else 1

    def forward(self, x):
        x = x + self.multiattn(x) * self.reweight
        x = x + self.ffn(x) * self.reweight
        return x


class ConvUnit(nn.Module):
    def __init__(self,
                 in_channels,
                 mid_channels,
                 out_channels,
                 kernel_size=3):
        super(ConvUnit, self).__init__()
        if kernel_size == 3:
            self.basic_unit = nn.Sequential(
                nn.Conv2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=3, stride=1, padding=1,
                          bias=False),
                nn.ReLU(True),
                nn.Conv2d(in_channels=mid_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1,
                          bias=False),
            )
        else:
            self.basic_unit = nn.Sequential(
                nn.Conv2d(in_channels=in_channels, out_channels=mid_channels, kernel_size=1, stride=1,
                          bias=False),
                nn.ReLU(True),
                nn.Conv2d(in_channels=mid_channels, out_channels=out_channels, kernel_size=1, stride=1,
                          bias=False),
            )

    def forward(self, input):
        return self.basic_unit(input)


class Get_Grad(nn.Module):
    def __init__(self, in_channels=1):
        super(Get_Grad, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1, padding=1,
                               bias=False)
        nn.init.constant_(self.conv1.weight, -1)
        for i in range(in_channels):
            for j in range(in_channels):
                nn.init.constant_(self.conv1.weight[j, i, 1, 1], 8).cuda()
        for param in self.conv1.parameters():
            param.requires_grad = False

    def forward(self, x1):
        edge_map = self.conv1(x1)
        return edge_map


class CFI(nn.Module):
    def __init__(self, xs_channel=4, xg_channel=4, n_feat=64):
        super(CFI, self).__init__()
        self.xg_channel = xg_channel
        self.xs_channel = xs_channel
        self.fu = ConvUnit(in_channels=xg_channel + xs_channel, out_channels=xg_channel + xs_channel,
                           mid_channels=n_feat)
        self.trans1 = ConvUnit(in_channels=xs_channel * 2, out_channels=xs_channel, mid_channels=n_feat)
        self.trans2 = ConvUnit(in_channels=xg_channel * 2, out_channels=xg_channel, mid_channels=n_feat)

    def forward(self, xs, xg):
        tmp = torch.cat([xs, xg], dim=1)
        tmp = self.fu(tmp)
        xs = xs - self.trans1(torch.cat([xs, tmp[:, :self.xs_channel, :, :]], dim=1))
        xg = xg - self.trans2(torch.cat([xg, tmp[:, -self.xg_channel:, :, :]], dim=1))
        del tmp
        return xs, xg


def upsample(x, h, w):
    return F.interpolate(x, size=[h, w], mode='bicubic', align_corners=True)


class Ms_fusion(nn.Module):
    def __init__(self, channel=1):
        super(Ms_fusion, self).__init__()
        mid_channels = channel * 2
        out_channels = channel * 4
        self.Ps1 = nn.Sequential(
            nn.Conv2d(channel, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )
        self.Ps2 = nn.Sequential(
            nn.Conv2d(channel * 2, out_channels * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )
        self.Ps3 = nn.Sequential(
            nn.Conv2d(channel * 3, out_channels * 3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )
        self.scale = 2

    def forward(self, f1, f2, f3, f4):
        f4 = self.Ps1(f4)
        f34 = torch.cat([f3, f4], dim=1)
        f34 = self.Ps2(f34)
        f234 = torch.cat([f2, f34], dim=1)
        f234 = self.Ps3(f234)
        # print('f1size:{}'.format(f1.size()))
        # print('f234size:{}'.format(f234.size()))
        f1234 = torch.cat([f1, f234], dim=1)
        # print('f1234size:{}'.format(f1234.size()))
        return f1234


class DownModel(nn.Module):
    def __init__(self, H=512):
        super(DownModel, self).__init__()
        self.donw1 = nn.AdaptiveMaxPool2d((H // 2, H // 2))
        self.donw2 = nn.AdaptiveMaxPool2d((H // 4, H // 4))
        self.donw3 = nn.AdaptiveMaxPool2d((H // 8, H // 8))

    def forward(self, inputs):
        output1 = self.donw1(inputs)
        output2 = self.donw2(inputs)
        output3 = self.donw3(inputs)
        return inputs, output1, output2, output3


class UpModel(nn.Module):
    def __init__(self, ms_channels=8, H=128):
        super(UpModel, self).__init__()
        self.up1 = nn.Sequential(
            nn.Conv2d(ms_channels, ms_channels * 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(ms_channels * 2, ms_channels * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(2)
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(ms_channels, ms_channels * 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(ms_channels * 4, ms_channels * 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(4)
        )
        self.donw1 = nn.AdaptiveMaxPool2d((H // 2, H // 2))

    def forward(self, inputs):
        output1 = self.up1(inputs)
        output2 = self.up2(inputs)
        output3 = self.donw1(inputs)
        return output2, output1, inputs, output3

class Up(nn.Module):

    def __init__(self, in_channel, up):
        super().__init__()
        self.conv_up1 = nn.Conv2d(in_channels=in_channel, out_channels=in_channel * up * up, kernel_size=3,
                                 stride=1, padding=1, bias=True)
        self.up_size = up

    def mapping(self, x):
        B, C, H, W = x.shape
        C1, H1, W1 = C // (self.up_size * self.up_size), H * self.up_size, W * self.up_size
        x = x.reshape(B, C1, self.up_size, self.up_size, H, W)
        x = x.permute(0, 1, 4, 2, 5, 3)
        x = x.reshape(B, C1, H1, W1)
        return x

    def forward(self, x):
        x = self.conv_up1(x)
        return self.mapping(x)

class EPM(nn.Module):
    def __init__(self, ms_channels=8, n_feat=64, xs_channel=8):
        super(EPM, self).__init__()
        self.E_lrms = ConvUnit(in_channels=ms_channels, mid_channels=n_feat, out_channels=n_feat, kernel_size=1)
        self.up = Up(in_channel=n_feat, up=4)
        self.E_hrms = ConvUnit(in_channels=ms_channels, mid_channels=n_feat, out_channels=n_feat, kernel_size=1)
        self.fusion = ConvUnit(in_channels=n_feat, mid_channels=n_feat, out_channels=xs_channel,
                               kernel_size=3)
        self.spe = speTransBlock(convDim=xs_channel)

    def forward(self, HR, LR):
        f_hr = self.E_hrms(HR)
        f_lr = self.up(self.E_lrms(LR))
        ms_res = f_hr - f_lr
        f_inf = self.spe(self.fusion(ms_res))

        return f_inf


class APM(nn.Module):
    def __init__(self, ms_channels, n_feat, pan_channels, xg_channel):
        super(APM, self).__init__()
        self.LAP = Get_Grad(in_channels=pan_channels)  # todo pan_channels => n_feat
        self.get_PAN = ConvUnit(in_channels=ms_channels, mid_channels=n_feat, out_channels=pan_channels)
        self.fusion = ConvUnit(in_channels=pan_channels, mid_channels=n_feat, out_channels=xg_channel,
                               kernel_size=1)
        self.spa = spaTransBlock(convDim=xg_channel)

    def forward(self, HR, PAN):
        dPAN = self.LAP(PAN)
        _dHR = self.LAP(self.get_PAN(HR))
        dPAN_Res = dPAN - _dHR
        f_tex = self.fusion(dPAN_Res)
        f_tex = self.spa(f_tex)
        return f_tex

class EBE(nn.Module):
    def __init__(self, ms_channels=8, pan_channels=1, n_feat=64, xs_channel=8):
        super(EBE, self).__init__()

        self.conv1 = ConvUnit(in_channels=pan_channels, mid_channels=n_feat, out_channels=n_feat, kernel_size=1)
        self.conv2 = ConvUnit(in_channels=ms_channels, mid_channels=n_feat, out_channels=n_feat, kernel_size=1)
        self.mean = nn.AvgPool2d(kernel_size=3, stride=1, padding=1, count_include_pad=False)  # nn.AdaptiveAvgPool2d(1)
        self.up = Up(in_channel=n_feat, up=4)
        self.conv11 = ConvUnit(in_channels=n_feat, mid_channels=n_feat, out_channels=xs_channel,
                               kernel_size=3)
        self.spe = speTransBlock(convDim=xs_channel)
        self.scale = nn.AvgPool2d(kernel_size=4)  # nn.AdaptiveAvgPool2d((up_h, up_h))

    def forward(self, HR, LR):  # pan, ms
        # print("HR input size:", HR.size())
        pan_feat = self.conv1(HR)
        # print("After conv1:", pan_feat.size())
        pan_to_lms = self.mean(pan_feat)
        # print("After mean:", pan_to_lms.size())
        ms_to_lms = self.up(self.conv2(LR))
        fake_lms_res = self.conv11(pan_to_lms - ms_to_lms)
        fake_ms = self.spe(fake_lms_res)
        fake_ms = self.scale(fake_ms)

        return fake_ms

class ABE(nn.Module):
    def __init__(self, pan_channels=1, ms_channels=8, n_feat=64):
        super(ABE, self).__init__()
        self.up = Up(in_channel=ms_channels, up=4)
        self.conv1 = ConvUnit(in_channels=ms_channels, mid_channels=n_feat, out_channels=pan_channels, kernel_size=1)
        self.conv11 = ConvUnit(in_channels=pan_channels, mid_channels=n_feat, out_channels=pan_channels,
                               kernel_size=3)
        self.spa = spaTransBlock(convDim=pan_channels)

    def forward(self, HR, LR):  # pan, ms
        ms_to_pan = self.conv1(self.up(LR))
        # print(h1.size(), l1.size())
        # print(h2.size(), l2.size())
        # print(h3.size(), l3.size())
        # print(h4.size(), l4.size())
        fake_pan_res = self.conv11(ms_to_pan - HR)
        fake_pan= self.spa(fake_pan_res)
        # xs = torch.mean(xs, dim=1, keepdim=True)

        return fake_pan

class prox(nn.Module):
    def __init__(self, ms_channels=8, n_feat=64, pan_channels=1, xs_channel=4, xg_channel=3):
        super(prox, self).__init__()
        self.AT = nn.Sequential(
            ConvUnit(in_channels=ms_channels, mid_channels=n_feat, out_channels=ms_channels, kernel_size=3),
            # nn.Upsample(size=(H, H), mode='bicubic')  # todo
            Up(in_channel=ms_channels, up=4)
        )
        self.A = nn.Sequential(
            ConvUnit(in_channels=ms_channels, mid_channels=n_feat, out_channels=ms_channels, kernel_size=3),
            nn.AvgPool2d(kernel_size=4)  # nn.Upsample(size=(H // 4, H // 4), mode='bicubic')
        )
        self.CT = ConvUnit(in_channels=pan_channels, mid_channels=n_feat, out_channels=ms_channels, kernel_size=1)
        self.C = ConvUnit(in_channels=ms_channels, mid_channels=n_feat, out_channels=pan_channels, kernel_size=1)
        self.EPMT = ConvUnit(in_channels=xs_channel, mid_channels=n_feat, out_channels=ms_channels, kernel_size=3)
        self.APMT = ConvUnit(in_channels=xg_channel, out_channels=ms_channels, mid_channels=n_feat, kernel_size=3)
        self.EBET = ConvUnit(in_channels=xs_channel, mid_channels=n_feat, out_channels=ms_channels, kernel_size=3)
        self.ABET = ConvUnit(in_channels=xs_channel, mid_channels=n_feat, out_channels=ms_channels, kernel_size=3)

        self.u1 = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1) * 0.5)
        self.u2 = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1) * 0.5)
        self.u3 = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1) * 0.5)
        self.u4 = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1) * 0.5)

    def forward(self, H0, ms, pan, d11, d21, d31, d41, b11, b21, b31, b41, xs, xg):
        dH1 = self.u1 * self.AT(self.A(H0) - ms) + (1 - self.u1) * self.CT(self.C(H0) - pan)
        dH2 = self.u2 * self.EPMT(xs - d11 + b11) + (1 - self.u2) * self.APMT(xg - d21 + b21)
        dH3 = self.u3 * self.EBET(xs - d31 + b31) + self.u4 * self.ABET(xs - d41 + b41)
        return dH1 + dH2 + dH3, dH1, dH2, dH3, dH2+dH3


class one_step(nn.Module):
    def __init__(self,
                 ms_channels, pan_channels, xg_channel, xs_channel, n_feat):
        super(one_step, self).__init__()
        self.n_feat = n_feat
        # self.spap = BlockMaskedConv2d(xg_channel, xg_channel, kernel_size=2 * 3 - 1, stride=1, padding=3 - 1)
        # self.spep = BlockMaskedConv2d(xs_channel, xs_channel, kernel_size=2 * 3 - 1, stride=1, padding=3 - 1)
        self.EPM = EPM(ms_channels=ms_channels, n_feat=self.n_feat, xs_channel=xs_channel)
        self.APM = APM(ms_channels=ms_channels, pan_channels=pan_channels, n_feat=self.n_feat, xg_channel=xg_channel)
        self.EBE = EBE(ms_channels=ms_channels, pan_channels=pan_channels, n_feat=self.n_feat, xs_channel=xs_channel)
        self.ABE = ABE(pan_channels=pan_channels, ms_channels=ms_channels, n_feat=self.n_feat)
        self.u1 = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1) * 0.0001)
        self.u2 = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1) * 0.0001)
        self.u3 = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1) * 0.0001)
        self.u4 = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1) * 0.0001)
        self.a = torch.nn.Parameter(torch.ones(1, ms_channels, 1, 1))
        self.prox = prox(ms_channels=ms_channels, pan_channels=pan_channels, xg_channel=xg_channel,
                         xs_channel=xs_channel, n_feat=self.n_feat)
        self.CFI = CFI(xs_channel=xs_channel, xg_channel=xg_channel, n_feat=self.n_feat)

    def softshrink(self, x, mu):
        z = torch.zeros_like(x)
        x = torch.sign(x) * torch.maximum(torch.abs(x) - mu, z)
        return x

    def forward(self, H0, ms, pan, b1, b2, b3, b4, d1, d2, d3, d4):
        fake_ms = self.EBE(pan, ms)
        fake_pan = self.ABE(pan, ms)
        xs = self.EPM(H0, fake_ms)
        xg = self.APM(H0, fake_pan)
        # print(xs.size(), xg.size())
        xs, xg = self.CFI(xs, xg)
        # xs, xg = self.spep(xs), self.spap(xg)
        # print(xs.size(), xg.size())
        d11 = self.softshrink(xs + b1, self.u1)
        d21 = self.softshrink(xg + b2, self.u2)
        d31 = self.softshrink(xs + b3, self.u3)
        d41 = self.softshrink(xs + b4, self.u4)
        b11 = b1 + xs - d1
        b21 = b2 + xg - d2
        b31 = b3 + xs - d3
        b41 = b4 + xs - d4
        # print(d11.size(), d21.size(), b11.size(), b21.size())
        # H1 = H0 + self.a * self.prox(H0, ms, pan, d11, d21, d31, d41, b11, b21, b31, b41, xs, xg)
        priors, p1, p2, p3, p23 = self.prox(H0, ms, pan, d11, d21, d31, d41, b11, b21, b31, b41, xs, xg)
        H1 = H0 + self.a * priors
        return H1, b11, b21, b31, b41, d11, d21, d31, d41, xs, xg, fake_ms, fake_pan, priors, p1, p2, p3, p23


class Network(nn.Module):
    def __init__(self, args,
                 ms_channels=8,
                 pan_channels=1,
                 stage=5,
                 n_feat=32):
        super(Network, self).__init__()
        self.n_feat = n_feat
        self.ms_channels = ms_channels
        self.pan_channels = pan_channels
        self.xg_channels = ms_channels
        self.xs_channels = ms_channels
        self.stage = stage
        self.iters = nn.ModuleList()
        for i in range(self.stage):
            self.iters.append(self.make_step())
        self.dense_fuse = ConvUnit(in_channels=self.ms_channels * self.stage, out_channels=self.ms_channels,
                                   mid_channels=self.n_feat)

    def make_step(self):
        return one_step(ms_channels=self.ms_channels, pan_channels=self.pan_channels, xs_channel=self.xs_channels,
                        xg_channel=self.xg_channels, n_feat=self.n_feat)

    def forward(self, ms, lms, pan):
        b, c, h, w = pan.shape
        H0 = lms  # upsample(ms, h, w)
        b, c, h, w = H0.shape
        H_menmery = []
        b1_mem, b2_mem, b3_mem, b4_mem, d1_mem, d2_mem, d3_mem, d4_mem, xs_mem, xg_mem, fm_mem, fp_mem = [], [], [], [], [], [], [], [], [], [], [], []
        ps_mem, p1_mem, p2_mem, p3_mem, p23_mem = [], [], [], [], []
        d1 = torch.zeros((b, self.xs_channels, h, w), requires_grad=False).cuda()
        d2 = torch.zeros((b, self.xg_channels, h, w), requires_grad=False).cuda()
        d3 = torch.zeros((b, self.xs_channels, h, w), requires_grad=False).cuda()
        d4 = torch.zeros((b, self.xs_channels, h, w), requires_grad=False).cuda()
        b1 = torch.zeros_like(d1, requires_grad=False).cuda()
        b2 = torch.zeros_like(d2, requires_grad=False).cuda()
        b3 = torch.zeros_like(d2, requires_grad=False).cuda()
        b4 = torch.zeros_like(d2, requires_grad=False).cuda()

        for i in range(self.stage):
            H0, b1, b2, b3, b4, d1, d2, d3, d4, xs, xg, fake_ms, fake_pan, ps, p1, p2, p3, p23 = self.iters[i](H0, ms, pan, b1, b2, b3, b4, d1, d2, d3, d4)
            H_menmery.append(H0)
            b1_mem.append(b1)
            b2_mem.append(b2)
            b3_mem.append(b3)
            b4_mem.append(b4)
            d1_mem.append(d1)
            d2_mem.append(d2)
            d3_mem.append(d3)
            d4_mem.append(d4)
            xs_mem.append(xs)
            xg_mem.append(xg)
            fm_mem.append(fake_ms)
            fp_mem.append(fake_pan)
            ps_mem.append(ps)
            p1_mem.append(p1)
            p2_mem.append(p2)
            p3_mem.append(p3)
            p23_mem.append(p23)
        tmp = self.dense_fuse(torch.cat(H_menmery, dim=1))
        xg_t = torch.cat(xg_mem, dim=1)
        xs_t = torch.cat(xs_mem, dim=1)
        b1_t = torch.cat(b1_mem, dim=1)
        b2_t = torch.cat(b2_mem, dim=1)
        b3_t = torch.cat(b3_mem, dim=1)
        b4_t = torch.cat(b4_mem, dim=1)
        d1_t = torch.cat(d1_mem, dim=1)
        d2_t = torch.cat(d2_mem, dim=1)
        d3_t = torch.cat(d3_mem, dim=1)
        d4_t = torch.cat(d4_mem, dim=1)
        fm_t = torch.cat(fm_mem, dim=1)
        fp_t = torch.cat(fp_mem, dim=1)
        ps_t = torch.cat(ps_mem, dim=1)
        p1_t = torch.cat(p1_mem, dim=1)
        p2_t = torch.cat(p2_mem, dim=1)
        p3_t = torch.cat(p3_mem, dim=1)
        p23_t = torch.cat(p23_mem, dim=1)
        H_t = torch.cat(H_menmery, dim=1)
        H0 = H0 + tmp
        return H0  #, H_t, tmp, b1_t, b2_t, b3_t, b4_t, d1_t, d2_t, d3_t, d4_t, xs_t, xg_t, fm_t, fp_t, ps_t, p1_t, p2_t, p3_t, p23_t, lms, pan


class Loss_Function(nn.Module):
    def __init__(self, s=0.1):
        super(Loss_Function, self).__init__()
        self.lossl1 = nn.L1Loss()
        self.get_grad = Get_Grad(in_channels=8)
        self.s = s

    def forward(self, out, target):
        H = out.cuda()
        target = target.cuda()
        loss = self.lossl1(H, target)
        loss2 = self.lossl1(self.get_grad(H), self.get_grad(target))
        return loss + self.s * torch.log(loss2)


if __name__ == '__main__':
    from thop import profile
    import time
    net = Network().cuda()
    ms = torch.rand(1, 8, 16, 16).cuda()
    lms = torch.rand(1, 8, 64, 64).cuda()
    pan = torch.rand(1, 1, 64, 64).cuda()

    for i in range(10):
        t1 = time.time()
        out = net(ms, lms, pan)
        t2 = time.time() - t1
        print('time: {}'.format(t2))
    macs, params = profile(net, (ms, lms, pan))
    flops = macs * 2
    print(out.shape)
    print('Computational complexity (Gflops): ', str(flops / 1000 ** 3) + 'G', 'Computational complexity: ',
          str(macs / 1000 ** 3) + 'G', 'Number of parameters: ', str(params / 1000000) + 'M')

