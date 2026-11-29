# -*- encoding: utf-8 -*-
'''
@File    :   SDSI_Net_v2.py
@Time    :   2025/8/30 20:39:06
@Author  :   Liuch(laxio)
@Version :   1.0
@Source  :   own
@Note    :   own
@Contact :   chuang.liu@whu.edu.cn
'''
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Set

import torch
import torch.nn as nn
import torch.nn.functional as F



def minmax_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_min = x.amin(dim=(-2, -1), keepdim=True)
    x_max = x.amax(dim=(-2, -1), keepdim=True)
    return (x - x_min) / (x_max - x_min + eps)


def safe_l2norm(x: torch.Tensor, dim: int, eps: float = 1e-8) -> torch.Tensor:
    return torch.norm(x, p=2, dim=dim, keepdim=True).clamp_min(eps)


def _get_nested(cfg, *keys, default=None):
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _get_model_attr(model, name: str, default=None):
    if hasattr(model, name):
        return getattr(model, name)
    if hasattr(model, 'module') and hasattr(model.module, name):
        return getattr(model.module, name)
    return default



class FixedSobel(nn.Module):
    def __init__(self):
        super().__init__()
        gx = torch.tensor([[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]], dtype=torch.float32)
        gy = torch.tensor([[1, 2, 1],
                           [0, 0, 0],
                           [-1, -2, -1]], dtype=torch.float32)
        self.register_buffer("gx", gx.view(1, 1, 3, 3))
        self.register_buffer("gy", gy.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > 1:
            x = x.mean(dim=1, keepdim=True)
        gx = F.conv2d(x, self.gx, padding=1)
        gy = F.conv2d(x, self.gy, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)


class FixedLaplacian(nn.Module):
    def __init__(self):
        super().__init__()
        k = torch.tensor([[0, -1, 0],
                          [-1, 4, -1],
                          [0, -1, 0]], dtype=torch.float32)
        self.register_buffer("k", k.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > 1:
            x = x.mean(dim=1, keepdim=True)
        return F.conv2d(x, self.k, padding=1)


def low_pass(x: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)


def high_pass(x: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    return x - low_pass(x, kernel_size)


class ConvNormAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(ch, ch, 3, 1, 1),
            ConvNormAct(ch, ch, 3, 1, 1, act=False),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))



class AblationConfig:

    def __init__(self, cfg: Optional[dict]):
        ab = _get_nested(cfg or {}, 'sdsi', 'ablation', default={}) or {}
        self.selective_injection = bool(ab.get('selective_injection', True))
        self.injection_mode = str(ab.get('injection_mode', 'full'))
        self.pan_decomposition = bool(ab.get('pan_decomposition', True))
        self.use_U = bool(ab.get('use_U', True))
        self.use_B = bool(ab.get('use_B', True))
        self.use_T = bool(ab.get('use_T', True))
        self.concept_bottleneck_gate = bool(ab.get('concept_bottleneck_gate', True))
        self.blackbox_gate = bool(ab.get('blackbox_gate', False))
        self.use_prototypes = bool(ab.get('use_prototypes', True))
        self.use_prototype_mixer = bool(ab.get('use_prototype_mixer', True))

        valid_modes = {'full', 'edge_only', 'texture_only'}
        if self.injection_mode not in valid_modes:
            raise ValueError(f"Unsupported injection_mode: {self.injection_mode}")


class RegionRegConfig:

    def __init__(self, cfg: Optional[dict]):
        rr = _get_nested(cfg or {}, 'sdsi', 'region_regularization', default={}) or {}
        self.core_only = bool(rr.get('core_only', True))
        self.core_kernel = int(rr.get('core_kernel', 3))
        self.adjacent_only = bool(rr.get('adjacent_only', True))
        self.confidence_weighted = bool(rr.get('confidence_weighted', True))
        self.confidence_mode = str(rr.get('confidence_mode', 'variance'))   # variance | uniform
        self.min_region_pixels = int(rr.get('min_region_pixels', 8))
        self.margin = float(rr.get('margin', 1.0))

        if self.core_kernel % 2 == 0:
            self.core_kernel += 1
        if self.confidence_mode not in ['variance', 'uniform']:
            raise ValueError(f"Unsupported confidence_mode: {self.confidence_mode}")


@dataclass
class LossStageConfig:

    current_stage: str = 'main'
    use_sam_in_finetune: bool = True
    use_bd_in_finetune: bool = False
    use_intra_in_finetune: bool = True
    use_mono_in_finetune: bool = True
    use_inter_in_finetune: bool = False
    use_cf_in_finetune: bool = False

    @classmethod
    def from_cfg(cls, cfg: Optional[dict]):
        st = _get_nested(cfg or {}, 'sdsi', 'loss_stage', default={}) or {}
        return cls(
            current_stage=str(st.get('current_stage', 'main')),
            use_sam_in_finetune=bool(st.get('use_sam_in_finetune', True)),
            use_bd_in_finetune=bool(st.get('use_bd_in_finetune', False)),
            use_intra_in_finetune=bool(st.get('use_intra_in_finetune', True)),
            use_mono_in_finetune=bool(st.get('use_mono_in_finetune', True)),
            use_inter_in_finetune=bool(st.get('use_inter_in_finetune', False)),
            use_cf_in_finetune=bool(st.get('use_cf_in_finetune', False)),
        )


class SpectralAnchorEncoder(nn.Module):
    def __init__(self, in_ch: int, feat_ch: int = 64, emb_ch: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            ConvNormAct(in_ch, feat_ch, 3, 1, 1),
            ResidualBlock(feat_ch),
            ResidualBlock(feat_ch),
        )
        self.anchor_head = nn.Sequential(
            ResidualBlock(feat_ch),
            ResidualBlock(feat_ch),
        )
        self.embed_head = nn.Sequential(
            ConvNormAct(feat_ch, feat_ch, 3, 1, 1),
            nn.Conv2d(feat_ch, emb_ch, 1)
        )

    def forward(self, x):
        feat = self.stem(x)
        Fs = self.anchor_head(feat)
        Es = self.embed_head(feat)
        return Fs, Es


class PrototypeExtractor(nn.Module):
    def __init__(self, emb_ch: int, num_proto: int = 16):
        super().__init__()
        self.num_proto = num_proto
        self.assign_head = nn.Conv2d(emb_ch, num_proto, 1)

    def forward(self, E: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, De, H, W = E.shape
        logits = self.assign_head(E)
        Q = F.softmax(logits, dim=1)
        E_flat = E.view(B, De, H * W)
        Q_flat = Q.view(B, self.num_proto, H * W)
        denom = Q_flat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        R = torch.bmm(Q_flat, E_flat.transpose(1, 2)) / denom
        return Q, R


class PrototypeRelationMixer(nn.Module):

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim)
        )

    def forward(self, R: torch.Tensor) -> torch.Tensor:
        x = self.norm1(R)
        x, _ = self.attn(x, x, x, need_weights=False)
        R = R + x
        R = R + self.mlp(self.norm2(R))
        return R


class PrototypeProjector(nn.Module):
    def forward(self, Q: torch.Tensor, R_refined: torch.Tensor) -> torch.Tensor:
        B, K, H, W = Q.shape
        D = R_refined.shape[-1]
        Q_flat = Q.view(B, K, H * W)
        E_ctx = torch.bmm(R_refined.transpose(1, 2), Q_flat)
        return E_ctx.view(B, D, H, W)


class PANStructureDecomposer(nn.Module):
    """
    Explicit priors + learnable refinement.
    """
    def __init__(self, feat_ch: int = 64):
        super().__init__()
        self.sobel = FixedSobel()
        self.lap = FixedLaplacian()

        self.edge_refine = nn.Sequential(
            ConvNormAct(3, feat_ch, 3, 1, 1),
            ResidualBlock(feat_ch),
            nn.Conv2d(feat_ch, feat_ch, 1)
        )
        self.tex_refine = nn.Sequential(
            ConvNormAct(3, feat_ch, 3, 1, 1),
            ResidualBlock(feat_ch),
            nn.Conv2d(feat_ch, feat_ch, 1)
        )

    def forward(self, P: torch.Tensor) -> Dict[str, torch.Tensor]:
        grad = self.sobel(P)
        lap = self.lap(P).abs()
        hp = high_pass(P, kernel_size=5).abs()

        edge_raw = minmax_norm(0.5 * grad + 0.5 * lap)
        tex_raw = minmax_norm(hp)

        edge_feat = self.edge_refine(torch.cat([P, grad, lap], dim=1))
        tex_feat = self.tex_refine(torch.cat([P, hp, tex_raw], dim=1))

        return {
            "Fp_edge": edge_feat,
            "Fp_tex": tex_feat,
            "edge_raw": edge_raw,
            "tex_raw": tex_raw
        }


class PANSingleBranchEncoder(nn.Module):
    """
    Used in the noDecomp ablation.
    """
    def __init__(self, feat_ch: int = 64):
        super().__init__()
        self.sobel = FixedSobel()
        self.lap = FixedLaplacian()
        self.encoder = nn.Sequential(
            ConvNormAct(3, feat_ch, 3, 1, 1),
            ResidualBlock(feat_ch),
            ResidualBlock(feat_ch),
            nn.Conv2d(feat_ch, feat_ch, 1)
        )

    def forward(self, P: torch.Tensor) -> Dict[str, torch.Tensor]:
        grad = self.sobel(P)
        lap = self.lap(P).abs()
        feat = self.encoder(torch.cat([P, grad, lap], dim=1))
        return {
            "Fp_edge": feat,
            "Fp_tex": feat,
            "edge_raw": minmax_norm(grad),
            "tex_raw": minmax_norm(high_pass(P, kernel_size=5).abs())
        }



class ConceptGuidedGate(nn.Module):
    """
    Explicit concept bottleneck gate:
      G = sigmoid(alpha U + beta B - gamma T + residual(U,B,T))
    """
    def __init__(self, ablation: AblationConfig, hidden_ch: int = 32, feat_ch: int = 64):
        super().__init__()
        self.ab = ablation
        self.sobel = FixedSobel()

        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.refine = nn.Sequential(
            ConvNormAct(3, hidden_ch, 3, 1, 1),
            ConvNormAct(hidden_ch, hidden_ch, 3, 1, 1),
            nn.Conv2d(hidden_ch, 1, 1)
        )

        self.generic_gate = nn.Sequential(
            ConvNormAct(3, hidden_ch, 3, 1, 1),
            ConvNormAct(hidden_ch, hidden_ch, 3, 1, 1),
            nn.Conv2d(hidden_ch, 1, 1)
        )

        self.blackbox_gate = nn.Sequential(
            ConvNormAct(feat_ch + 1, hidden_ch, 3, 1, 1),
            ConvNormAct(hidden_ch, hidden_ch, 3, 1, 1),
            nn.Conv2d(hidden_ch, 1, 1)
        )

    def spectral_uncertainty(self, Q: torch.Tensor) -> torch.Tensor:
        K = Q.size(1)
        U = -(Q * torch.log(Q.clamp_min(1e-8))).sum(dim=1, keepdim=True) / math.log(K)
        return minmax_norm(U)

    def boundary_consistency(self, ms_up: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        ms_luma = ms_up.mean(dim=1, keepdim=True)
        gm = self.sobel(ms_luma)
        gp = self.sobel(pan)
        B = gm * gp
        return minmax_norm(B)

    def texture_interference(self, pan: torch.Tensor, Bmap: torch.Tensor) -> torch.Tensor:
        hp = high_pass(pan, kernel_size=5).abs()
        T = hp * (1.0 - Bmap)
        return minmax_norm(T)

    def _apply_concept_ablation(self, U: torch.Tensor, B: torch.Tensor, T: torch.Tensor):
        if not self.ab.use_U:
            U = torch.zeros_like(U)
        if not self.ab.use_B:
            B = torch.zeros_like(B)
        if not self.ab.use_T:
            T = torch.zeros_like(T)
        return U, B, T

    def gate_from_concepts(self, U: torch.Tensor, B: torch.Tensor, T: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        U, B, T = self._apply_concept_ablation(U, B, T)

        if self.ab.concept_bottleneck_gate:
            a = F.softplus(self.alpha)
            b = F.softplus(self.beta)
            g = F.softplus(self.gamma)
            residual = self.refine(torch.cat([U, B, T], dim=1))
            logit = a * U + b * B - g * T + residual
            G = torch.sigmoid(logit)
            return G, residual
        else:
            residual = self.generic_gate(torch.cat([U, B, T], dim=1))
            G = torch.sigmoid(residual)
            return G, residual

    def blackbox_gate_from_feats(self, Fs: torch.Tensor, pan: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logit = self.blackbox_gate(torch.cat([Fs, pan], dim=1))
        G = torch.sigmoid(logit)
        return G, logit

    def forward(self, Q: torch.Tensor, ms_up: torch.Tensor, pan: torch.Tensor, Fs: torch.Tensor) -> Dict[str, torch.Tensor]:
        U = self.spectral_uncertainty(Q)
        B = self.boundary_consistency(ms_up, pan)
        T = self.texture_interference(pan, B)

        if self.ab.blackbox_gate:
            G, residual = self.blackbox_gate_from_feats(Fs, pan)
        else:
            G, residual = self.gate_from_concepts(U, B, T)

        U_used, B_used, T_used = self._apply_concept_ablation(U, B, T)

        return {
            "U": U,
            "B": B,
            "T": T,
            "U_used": U_used,
            "B_used": B_used,
            "T_used": T_used,
            "Gate": G,
            "GateResidual": residual
        }



class SelectiveInjector(nn.Module):
    def __init__(self, ablation: AblationConfig, feat_ch: int = 64, texture_scale: float = 0.35):
        super().__init__()
        self.ab = ablation
        self.texture_scale = texture_scale
        self.mix = nn.Sequential(
            ConvNormAct(feat_ch * 2, feat_ch, 3, 1, 1),
            ResidualBlock(feat_ch),
            ResidualBlock(feat_ch),
        )

    def forward(self, Fs: torch.Tensor, Fp_edge: torch.Tensor, Fp_tex: torch.Tensor, G: torch.Tensor):
        mode = self.ab.injection_mode
        if mode == 'edge_only':
            base_inj = Fp_edge
        elif mode == 'texture_only':
            base_inj = self.texture_scale * Fp_tex
        else:
            base_inj = Fp_edge + self.texture_scale * Fp_tex

        if self.ab.selective_injection:
            Finj = G * base_inj
        else:
            Finj = base_inj

        Ffus = self.mix(torch.cat([Fs, Finj], dim=1))
        return Ffus, Finj


class FusionDecoder(nn.Module):
    def __init__(self, feat_ch: int, out_ch: int):
        super().__init__()
        self.decoder = nn.Sequential(
            ResidualBlock(feat_ch),
            ResidualBlock(feat_ch),
            ConvNormAct(feat_ch, feat_ch, 3, 1, 1),
            nn.Conv2d(feat_ch, out_ch, 3, 1, 1)
        )

    def forward(self, x):
        return self.decoder(x)


# =========================================================
# Full SDSI-Net v2
# =========================================================

class SDSINetV2(nn.Module):
    def __init__(
        self,
        ms_channels: int = 4,
        feat_ch: int = 64,
        emb_ch: int = 32,
        num_proto: int = 16,
        proto_heads: int = 4,
        texture_scale: float = 0.35,
        cfg: Optional[dict] = None
    ):
        super().__init__()
        self.ms_channels = ms_channels
        self.cfg = cfg if isinstance(cfg, dict) else {}
        self.ab = AblationConfig(self.cfg)
        self.region_reg_cfg = RegionRegConfig(self.cfg)
        self.loss_stage_cfg = LossStageConfig.from_cfg(self.cfg)

        self.spec_enc = SpectralAnchorEncoder(ms_channels, feat_ch, emb_ch)

        self.proto_extract = PrototypeExtractor(emb_ch, num_proto)
        self.proto_mixer = PrototypeRelationMixer(emb_ch, num_heads=proto_heads)
        self.proto_project = PrototypeProjector()

        if self.ab.pan_decomposition:
            self.pan_decomp = PANStructureDecomposer(feat_ch)
        else:
            self.pan_decomp = PANSingleBranchEncoder(feat_ch)

        self.gate_module = ConceptGuidedGate(self.ab, hidden_ch=32, feat_ch=feat_ch)
        self.injector = SelectiveInjector(self.ab, feat_ch, texture_scale)
        self.decoder = FusionDecoder(feat_ch, ms_channels)

    def forward(self, ms_up: torch.Tensor, pan: torch.Tensor) -> Dict[str, torch.Tensor]:
        Fs, Es = self.spec_enc(ms_up)

        if self.ab.use_prototypes:
            Q, R = self.proto_extract(Es)
            if self.ab.use_prototype_mixer:
                R_refined = self.proto_mixer(R)
            else:
                R_refined = R
            E_ctx = self.proto_project(Q, R_refined)
            Es_refined = Es + E_ctx
        else:
            B, _, H, W = Es.shape
            Q = torch.ones(B, 1, H, W, device=Es.device, dtype=Es.dtype)
            R = Es.mean(dim=(-2, -1)).unsqueeze(1)
            R_refined = R
            Es_refined = Es

        pan_feats = self.pan_decomp(pan)
        Fp_edge = pan_feats["Fp_edge"]
        Fp_tex = pan_feats["Fp_tex"]

        gate_dict = self.gate_module(Q, ms_up, pan, Fs)
        G = gate_dict["Gate"]

        Ffus, Finj = self.injector(Fs, Fp_edge, Fp_tex, G)
        out = self.decoder(Ffus) + ms_up

        return {
            "out": out,
            "Fs": Fs,
            "Es": Es_refined,
            "Q": Q,
            "R": R,
            "R_refined": R_refined,
            "Fp_edge": Fp_edge,
            "Fp_tex": Fp_tex,
            "Finj": Finj,
            **pan_feats,
            **gate_dict,
        }




class ConceptProxyBuilder(nn.Module):
    """
    Builds weak supervision targets for U/B/T.
    """
    def __init__(self, num_regions: Optional[int] = None, pool_kernel: int = 7):
        super().__init__()
        self.sobel = FixedSobel()
        self.pool_kernel = pool_kernel
        self.num_regions = num_regions

    def uncertainty_from_labels(self, labels: torch.Tensor, num_regions: int) -> torch.Tensor:
        B, H, W = labels.shape
        valid = labels >= 0
        labels_safe = labels.clamp_min(0)
        one_hot = F.one_hot(labels_safe, num_classes=num_regions).permute(0, 3, 1, 2).float()
        one_hot = one_hot * valid.unsqueeze(1).float()

        probs = F.avg_pool2d(one_hot, kernel_size=self.pool_kernel, stride=1, padding=self.pool_kernel // 2)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-6)
        U = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1, keepdim=True) / math.log(num_regions)
        return minmax_norm(U)

    def boundary_consistency_proxy(self, ms_up: torch.Tensor, pan: torch.Tensor) -> torch.Tensor:
        ms_luma = ms_up.mean(dim=1, keepdim=True)
        gm = self.sobel(ms_luma)
        gp = self.sobel(pan)
        return minmax_norm(gm * gp)

    def texture_interference_proxy(self, pan: torch.Tensor, B_star: torch.Tensor) -> torch.Tensor:
        hp = high_pass(pan, kernel_size=5).abs()
        return minmax_norm(hp * (1.0 - B_star))

    def forward(
        self,
        ms_up: torch.Tensor,
        pan: torch.Tensor,
        region_labels: Optional[torch.Tensor] = None,
        num_regions: Optional[int] = None
    ) -> Dict[str, Optional[torch.Tensor]]:
        B_star = self.boundary_consistency_proxy(ms_up, pan)
        T_star = self.texture_interference_proxy(pan, B_star)

        U_star = None
        if region_labels is not None:
            nr = num_regions if num_regions is not None else self.num_regions
            if nr is None:
                nr = int(region_labels[region_labels >= 0].max().item()) + 1
            U_star = self.uncertainty_from_labels(region_labels, nr)

        return {
            "U_star": U_star,
            "B_star": B_star,
            "T_star": T_star
        }



def compute_region_core_mask(labels: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:

    if kernel_size <= 1:
        return labels >= 0

    x = labels.float().unsqueeze(0).unsqueeze(0)
    valid = (labels >= 0).float().unsqueeze(0).unsqueeze(0)
    pad = kernel_size // 2

    x_max = F.max_pool2d(x, kernel_size, stride=1, padding=pad)
    x_min = -F.max_pool2d(-x, kernel_size, stride=1, padding=pad)
    valid_mean = F.avg_pool2d(valid, kernel_size, stride=1, padding=pad)

    same_region = (x_max - x_min).abs() < 1e-6
    fully_valid = valid_mean > 0.999
    core = same_region & fully_valid
    return core.squeeze(0).squeeze(0)


def extract_adjacent_region_pairs(labels: torch.Tensor) -> Set[Tuple[int, int]]:

    pairs: Set[Tuple[int, int]] = set()

    left = labels[:, :-1]
    right = labels[:, 1:]
    mask = (left >= 0) & (right >= 0) & (left != right)
    if mask.any():
        a = left[mask].detach().cpu().tolist()
        b = right[mask].detach().cpu().tolist()
        for x, y in zip(a, b):
            pairs.add((int(min(x, y)), int(max(x, y))))

    up = labels[:-1, :]
    down = labels[1:, :]
    mask = (up >= 0) & (down >= 0) & (up != down)
    if mask.any():
        a = up[mask].detach().cpu().tolist()
        b = down[mask].detach().cpu().tolist()
        for x, y in zip(a, b):
            pairs.add((int(min(x, y)), int(max(x, y))))

    return pairs


def compute_region_confidence(feat_region: torch.Tensor, mode: str = 'variance') -> torch.Tensor:

    if feat_region.numel() == 0:
        return feat_region.new_tensor(0.0)
    if mode == 'uniform':
        return feat_region.new_tensor(1.0)

    proto = feat_region.mean(dim=0, keepdim=True)
    var = ((feat_region - proto) ** 2).mean()
    conf = torch.exp(-var.detach())
    return conf.clamp(0.05, 1.0)


def region_compact_separation_loss_regionaware(
    feat: torch.Tensor,
    labels: torch.Tensor,
    cfg: RegionRegConfig
) -> Tuple[torch.Tensor, torch.Tensor]:

    feat_hw = feat.permute(0, 2, 3, 1)  # [B,H,W,D]
    B, H, W, D = feat_hw.shape

    total_intra = feat.new_tensor(0.0)
    total_inter = feat.new_tensor(0.0)
    valid_batches = 0

    for b in range(B):
        fb = feat_hw[b]
        lb = labels[b]

        valid = lb >= 0
        if valid.sum() < 2:
            continue

        cls_ids = torch.unique(lb[valid])
        if len(cls_ids) < 2:
            continue

        core_mask = compute_region_core_mask(lb, kernel_size=cfg.core_kernel) if cfg.core_only else valid

        proto_dict = {}
        conf_dict = {}
        intra_num = feat.new_tensor(0.0)
        intra_den = feat.new_tensor(0.0)

        for cid in cls_ids:
            region_mask_full = (lb == cid) & valid

            if cfg.core_only:
                region_mask = region_mask_full & core_mask
                if int(region_mask.sum().item()) < cfg.min_region_pixels:
                    region_mask = region_mask_full
            else:
                region_mask = region_mask_full

            if int(region_mask.sum().item()) < cfg.min_region_pixels:
                continue

            region_feat = fb[region_mask]
            proto = region_feat.mean(dim=0, keepdim=True)
            conf = compute_region_confidence(region_feat, mode=cfg.confidence_mode) if cfg.confidence_weighted else feat.new_tensor(1.0)

            proto_dict[int(cid.item())] = proto
            conf_dict[int(cid.item())] = conf

            intra_r = ((region_feat - proto) ** 2).sum(dim=1).mean()
            intra_num = intra_num + conf * intra_r
            intra_den = intra_den + conf

        if len(proto_dict) < 2:
            continue

        intra = intra_num / intra_den.clamp_min(1e-6)

        if cfg.adjacent_only:
            pair_set = extract_adjacent_region_pairs(lb)
        else:
            ids = sorted(list(proto_dict.keys()))
            pair_set = set()
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    pair_set.add((ids[i], ids[j]))

        inter_num = feat.new_tensor(0.0)
        inter_den = feat.new_tensor(0.0)

        for rid1, rid2 in pair_set:
            if rid1 not in proto_dict or rid2 not in proto_dict:
                continue
            p1 = proto_dict[rid1]
            p2 = proto_dict[rid2]
            dist = torch.norm(p1 - p2, p=2)

            pair_conf = 0.5 * (conf_dict[rid1] + conf_dict[rid2]) if cfg.confidence_weighted else feat.new_tensor(1.0)
            inter_pair = F.relu(cfg.margin - dist)
            inter_num = inter_num + pair_conf * inter_pair
            inter_den = inter_den + pair_conf

        inter = inter_num / inter_den.clamp_min(1e-6) if inter_den.item() > 0 else feat.new_tensor(0.0)

        total_intra += intra
        total_inter += inter
        valid_batches += 1

    if valid_batches == 0:
        return feat.new_tensor(0.0), feat.new_tensor(0.0)

    return total_intra / valid_batches, total_inter / valid_batches



def reconstruction_l1(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, gt)


def sam_loss(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_n = pred / safe_l2norm(pred, dim=1, eps=eps)
    gt_n = gt / safe_l2norm(gt, dim=1, eps=eps)
    cos = (pred_n * gt_n).sum(dim=1).clamp(-1 + eps, 1 - eps)
    return torch.acos(cos).mean()


def boundary_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    sobel = FixedSobel().to(pred.device)
    gp = sobel(pred)
    gg = sobel(gt)
    return F.l1_loss(gp, gg)


def selective_suppression_loss(
    gate: torch.Tensor,
    fp_edge: torch.Tensor,
    fp_tex: torch.Tensor,
    w_tex: float = 1.0,
    w_edge: float = 0.25
) -> torch.Tensor:
    tex_term = (gate * fp_tex.abs().mean(dim=1, keepdim=True)).mean()
    edge_term = ((1.0 - gate) * fp_edge.abs().mean(dim=1, keepdim=True)).mean()
    return w_tex * tex_term + w_edge * edge_term


def concept_supervision_loss(
    outputs: Dict[str, torch.Tensor],
    proxies: Dict[str, Optional[torch.Tensor]]
) -> torch.Tensor:
    loss = outputs["Gate"].new_tensor(0.0)
    if proxies.get("U_star", None) is not None:
        loss = loss + F.l1_loss(outputs["U"], proxies["U_star"])
    if proxies.get("B_star", None) is not None:
        loss = loss + F.l1_loss(outputs["B"], proxies["B_star"])
    if proxies.get("T_star", None) is not None:
        loss = loss + F.l1_loss(outputs["T"], proxies["T_star"])
    return loss


def monotonicity_loss(
    model: 'SDSINetV2',
    U: torch.Tensor,
    B: torch.Tensor,
    T: torch.Tensor,
    delta: float = 0.05
) -> torch.Tensor:
    gate_module = _get_model_attr(model, 'gate_module')
    G0, _ = gate_module.gate_from_concepts(U, B, T)

    U_up = (U + delta).clamp(0.0, 1.0)
    B_up = (B + delta).clamp(0.0, 1.0)
    T_up = (T + delta).clamp(0.0, 1.0)

    GU, _ = gate_module.gate_from_concepts(U_up, B, T)
    GB, _ = gate_module.gate_from_concepts(U, B_up, T)
    GT, _ = gate_module.gate_from_concepts(U, B, T_up)

    loss_u = F.relu(G0 - GU).mean()
    loss_b = F.relu(G0 - GB).mean()
    loss_t = F.relu(GT - G0).mean()
    return loss_u + loss_b + loss_t


def counterfactual_faithfulness_loss(
    model: 'SDSINetV2',
    ms_up: torch.Tensor,
    pan: torch.Tensor,
    outputs: Dict[str, torch.Tensor],
    xi: float = 0.15,
    noise_mode: str = "gaussian"
) -> torch.Tensor:
    G = outputs["Gate"].detach()

    if noise_mode == "gaussian":
        delta = torch.randn_like(pan)
    else:
        delta = torch.sign(torch.randn_like(pan))

    pan_cf = pan + xi * (1.0 - G) * delta
    pan_cf = pan_cf.clamp(pan.min().item(), pan.max().item())

    out_cf = model(ms_up, pan_cf)["out"]
    return F.l1_loss(outputs["out"], out_cf)





class SDSILossV2(nn.Module):
    """
    Final Main stage:
        L_main = L_rec + lambda_sup * L_sup

    Final Fine-tuning stage:
        L_ft = L_main
             + lambda_intra * L_intra
             + lambda_inter * L_inter
    """
    def __init__(self, weights: LossWeights, stage_cfg: Optional[LossStageConfig] = None):
        super().__init__()
        self.w = weights
        self.stage_cfg = stage_cfg or LossStageConfig()

    def set_stage(self, stage: str):
        if stage not in ['main', 'finetune']:
            raise ValueError(f"Unsupported stage: {stage}")
        self.stage_cfg.current_stage = stage

    def _resolve_stage_cfg(self, model):
        stage_cfg = _get_model_attr(model, 'loss_stage_cfg', None)
        return stage_cfg if stage_cfg is not None else self.stage_cfg

    def _resolve_region_reg_cfg(self, model):
        rr_cfg = _get_model_attr(model, 'region_reg_cfg', None)
        return rr_cfg if rr_cfg is not None else RegionRegConfig(None)

    def _core_losses(
        self,
        outputs: Dict[str, torch.Tensor],
        gt: torch.Tensor,
        concept_proxies: Optional[Dict[str, Optional[torch.Tensor]]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred = outputs["out"]

        loss_rec = reconstruction_l1(pred, gt)
        loss_sup = selective_suppression_loss(outputs["Gate"], outputs["Fp_edge"], outputs["Fp_tex"])

        loss_concept = pred.new_tensor(0.0)
        if concept_proxies is not None:
            loss_concept = concept_supervision_loss(outputs, concept_proxies)

        total_core = (
            self.w.rec * loss_rec
            + self.w.sup * loss_sup
            + self.w.concept * loss_concept
        )

        logs = {
            "loss_rec": loss_rec.detach(),
            "loss_sup": loss_sup.detach(),
            "loss_concept": loss_concept.detach(),
        }
        return total_core, logs

    def _extended_losses(
        self,
        model,
        stage_cfg: LossStageConfig,
        ms_up: torch.Tensor,
        pan: torch.Tensor,
        outputs: Dict[str, torch.Tensor],
        gt: torch.Tensor,
        region_labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        pred = outputs["out"]
        ext_total = pred.new_tensor(0.0)
        logs = {}
        region_reg_cfg = self._resolve_region_reg_cfg(model)

        if stage_cfg.use_sam_in_finetune and self.w.sam > 0:
            loss_sam = sam_loss(pred, gt)
            ext_total = ext_total + self.w.sam * loss_sam
        else:
            loss_sam = pred.new_tensor(0.0)
        logs["loss_sam"] = loss_sam.detach()

        if stage_cfg.use_bd_in_finetune and self.w.bd > 0:
            loss_bd = boundary_loss(pred, gt)
            ext_total = ext_total + self.w.bd * loss_bd
        else:
            loss_bd = pred.new_tensor(0.0)
        logs["loss_bd"] = loss_bd.detach()

        if stage_cfg.use_intra_in_finetune and self.w.intra > 0 and region_labels is not None:
            loss_intra, _ = region_compact_separation_loss_regionaware(outputs["Es"], region_labels, region_reg_cfg)
            ext_total = ext_total + self.w.intra * loss_intra
        else:
            loss_intra = pred.new_tensor(0.0)
        logs["loss_intra"] = loss_intra.detach()

        if stage_cfg.use_inter_in_finetune and self.w.inter > 0 and region_labels is not None:
            _, loss_inter = region_compact_separation_loss_regionaware(outputs["Es"], region_labels, region_reg_cfg)
            ext_total = ext_total + self.w.inter * loss_inter
        else:
            loss_inter = pred.new_tensor(0.0)
        logs["loss_inter"] = loss_inter.detach()

        if stage_cfg.use_mono_in_finetune and self.w.mono > 0:
            loss_mono = monotonicity_loss(model, outputs["U_used"], outputs["B_used"], outputs["T_used"])
            ext_total = ext_total + self.w.mono * loss_mono
        else:
            loss_mono = pred.new_tensor(0.0)
        logs["loss_mono"] = loss_mono.detach()

        if stage_cfg.use_cf_in_finetune and self.w.cf > 0:
            loss_cf = counterfactual_faithfulness_loss(model, ms_up, pan, outputs)
            ext_total = ext_total + self.w.cf * loss_cf
        else:
            loss_cf = pred.new_tensor(0.0)
        logs["loss_cf"] = loss_cf.detach()

        return ext_total, logs

    def forward(
        self,
        model: SDSINetV2,
        ms_up: torch.Tensor,
        pan: torch.Tensor,
        outputs: Dict[str, torch.Tensor],
        gt: torch.Tensor,
        region_labels: Optional[torch.Tensor] = None,
        concept_proxies: Optional[Dict[str, Optional[torch.Tensor]]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        stage_cfg = self._resolve_stage_cfg(model)
        total_core, core_logs = self._core_losses(outputs, gt, concept_proxies)

        if stage_cfg.current_stage == 'main':
            total = total_core
            ext_logs = {
                "loss_sam": total_core.new_tensor(0.0),
                "loss_bd": total_core.new_tensor(0.0),
                "loss_intra": total_core.new_tensor(0.0),
                "loss_inter": total_core.new_tensor(0.0),
                "loss_mono": total_core.new_tensor(0.0),
                "loss_cf": total_core.new_tensor(0.0),
            }
        else:
            total_ext, ext_logs = self._extended_losses(
                model=model,
                stage_cfg=stage_cfg,
                ms_up=ms_up,
                pan=pan,
                outputs=outputs,
                gt=gt,
                region_labels=region_labels
            )
            total = total_core + total_ext

        log_dict = {
            "loss": total.detach(),
            "stage_main": total.new_tensor(1.0 if stage_cfg.current_stage == 'main' else 0.0),
            "stage_finetune": total.new_tensor(1.0 if stage_cfg.current_stage == 'finetune' else 0.0),
            **core_logs,
            **ext_logs,
        }
        return total, log_dict


# =========================================================
# Wrapper expected by solver
# =========================================================

class Network(SDSINetV2):
    def __init__(self, args=None):
        cfg = args if isinstance(args, dict) else {}
        mcfg = _get_nested(cfg, 'sdsi', 'model', default={}) or {}
        super().__init__(
            ms_channels=int(mcfg.get('ms_channels', 8)),
            feat_ch=int(mcfg.get('feat_ch', 64)),
            emb_ch=int(mcfg.get('emb_ch', 32)),
            num_proto=int(mcfg.get('num_proto', 16)),
            proto_heads=int(mcfg.get('proto_heads', 4)),
            texture_scale=float(mcfg.get('texture_scale', 0.35)),
            cfg=cfg
        )
