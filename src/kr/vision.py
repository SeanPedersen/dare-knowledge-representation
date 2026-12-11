"""Compact ResNet-9 vision backbone, GPU augmentations, corruptions, and chimeric OOD builders."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from kr.modules import (
    BilinearEnergyHead,
    BlindSlotGroupingHead,
    FactorizedLatent,
    MaskedSlotPredictor,
)


def _conv_bn_gelu(in_ch: int, out_ch: int, pool: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.GELU(),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class StructuredResNet9(nn.Module):
    """Fast CIFAR-10 ResNet-9 with factorized K x D dense latent and optional DREGA head."""

    def __init__(
        self,
        num_classes: int = 5,
        num_slots: int = 8,
        slot_dim: int = 64,
        base_width: int = 32,
        drega_variant: str = "none",
        group_dim: int = 64,
        partition_mode: str = "learned",
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.drega_variant = drega_variant

        w = base_width
        self.prep = _conv_bn_gelu(3, w, pool=False)
        self.layer1 = _conv_bn_gelu(w, w * 2, pool=True)
        self.res1 = nn.Sequential(_conv_bn_gelu(w * 2, w * 2), _conv_bn_gelu(w * 2, w * 2))
        self.layer2 = _conv_bn_gelu(w * 2, w * 4, pool=True)
        self.layer3 = _conv_bn_gelu(w * 4, w * 8, pool=True)
        self.res3 = nn.Sequential(_conv_bn_gelu(w * 8, w * 8), _conv_bn_gelu(w * 8, w * 8))
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.latent = FactorizedLatent(w * 8, num_slots, slot_dim, mode=partition_mode)
        self.classifier = nn.Linear(num_slots * slot_dim, num_classes)

        self.group_head: BlindSlotGroupingHead | None = None
        self.pred_head: MaskedSlotPredictor | None = None
        self.ebm_head: BilinearEnergyHead | None = None

        if drega_variant == "group":
            self.group_head = BlindSlotGroupingHead(num_slots, slot_dim, hidden_dim=slot_dim * 2, group_dim=group_dim)
        elif drega_variant == "pred":
            self.pred_head = MaskedSlotPredictor(num_slots, slot_dim, hidden_dim=slot_dim * 2)
        elif drega_variant == "ebm":
            self.ebm_head = BilinearEnergyHead(num_slots, slot_dim)
        elif drega_variant != "none":
            raise ValueError(f"Unknown drega_variant: {drega_variant!r}")

    def encode_slots(self, x: Tensor) -> Tensor:
        out = self.prep(x)
        out = self.layer1(out)
        out = out + self.res1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = out + self.res3(out)
        features = self.pool(out).flatten(1)
        return self.latent(features)

    def classify_slots(self, slots: Tensor) -> Tensor:
        return self.classifier(slots.reshape(slots.shape[0], -1))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        slots = self.encode_slots(x)
        logits = self.classify_slots(slots)
        return logits, slots


def gpu_augment_cifar(images: Tensor, pad: int = 4, crop_groups: int = 8) -> Tensor:
    """Fast GPU RandomHorizontalFlip + grouped RandomCrop(32, padding=4) via zero-copy slices."""
    batch_size, _, height, width = images.shape
    flip_mask = torch.rand(batch_size, 1, 1, 1, device=images.device) < 0.5
    augmented = torch.where(flip_mask, images.flip(-1), images)

    padded = F.pad(augmented, (pad, pad, pad, pad), mode="reflect")
    chunks = torch.chunk(padded, min(crop_groups, batch_size), dim=0)
    cropped = []
    for chunk in chunks:
        y0 = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        x0 = int(torch.randint(0, 2 * pad + 1, (1,)).item())
        cropped.append(chunk[:, :, y0 : y0 + height, x0 : x0 + width])
    return torch.cat(cropped, dim=0)


def make_patch_swap_chimeras(images: Tensor, labels: Tensor, seed: int = 42) -> Tensor:
    """Construct compositional OOD chimeras by splicing halves of two different known classes.

    Every local patch comes 100% from known ID classes, while the global feature pairing
    (e.g., top half airplane + bottom half cat) is an unfamiliar combination.
    """
    gen = torch.Generator(device=images.device).manual_seed(seed)
    n = images.shape[0]
    partner = torch.empty(n, dtype=torch.long, device=images.device)
    unique_classes = labels.unique()
    for cls in unique_classes:
        src_idx = (labels == cls).nonzero(as_tuple=True)[0]
        other_idx = (labels != cls).nonzero(as_tuple=True)[0]
        chosen = other_idx[torch.randint(0, other_idx.numel(), (src_idx.numel(),), generator=gen, device=images.device)]
        partner[src_idx] = chosen

    chimeras = images.clone()
    half_h = images.shape[2] // 2
    half_w = images.shape[3] // 2
    # Alternate horizontal and vertical splices across samples to prevent edge-axis shortcuts.
    even = torch.arange(n, device=images.device) % 2 == 0
    chimeras[even, :, half_h:, :] = images[partner[even], :, half_h:, :]
    chimeras[~even, :, :, half_w:] = images[partner[~even], :, :, half_w:]
    return chimeras


def make_jigsaw_ood(images: Tensor, grid: int = 4, seed: int = 43) -> Tensor:
    """Permute non-overlapping grid x grid patches of each ID image (same local textures, broken layout)."""
    gen = torch.Generator(device=images.device).manual_seed(seed)
    batch_size, channels, height, width = images.shape
    patch_h = height // grid
    patch_w = width // grid
    num_patches = grid * grid

    patches = (
        images.view(batch_size, channels, grid, patch_h, grid, patch_w)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(batch_size, num_patches, channels, patch_h, patch_w)
    )
    # Use a fixed derangement per sample so patches genuinely move.
    out = torch.empty_like(patches)
    for b in range(batch_size):
        perm = torch.randperm(num_patches, generator=gen, device=images.device)
        out[b] = patches[b, perm]

    return (
        out.view(batch_size, grid, grid, channels, patch_h, patch_w)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(batch_size, channels, height, width)
        .contiguous()
    )


def apply_gaussian_blur(images: Tensor, kernel_size: int = 3, sigma: float = 1.0) -> Tensor:
    """Pure PyTorch depthwise 2D Gaussian blur for corruption robustness evaluation."""
    coords = torch.arange(kernel_size, device=images.device, dtype=images.dtype) - (kernel_size - 1) / 2.0
    kernel_1d = torch.exp(-0.5 * (coords / sigma).pow(2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    weight = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(images.shape[1], 1, 1, 1)
    pad = kernel_size // 2
    return F.conv2d(F.pad(images, (pad, pad, pad, pad), mode="reflect"), weight, groups=images.shape[1])


def apply_center_occlusion(images: Tensor, box_size: int = 10) -> Tensor:
    """Zero out a centered box_size x box_size patch (normalized space = mean color)."""
    out = images.clone()
    h, w = images.shape[2], images.shape[3]
    y0 = (h - box_size) // 2
    x0 = (w - box_size) // 2
    out[:, :, y0 : y0 + box_size, x0 : x0 + box_size] = 0.0
    return out


class SpatialSlotResNet9(nn.Module):
    """ResNet-9 with optional Pre-GAP Spatial Attention Slots, Multi-Layer ANNA taps, & Cosine EBM.

    When spatial_slots=True, K learned spatial attention masks pool distinct regions of the
    4x4 feature map before per-slot linear projection (instead of splitting one GAP vector).
    """

    def __init__(
        self,
        num_classes: int = 10,
        num_slots: int = 8,
        slot_dim: int = 64,
        base_width: int = 32,
        spatial_slots: bool = False,
        drega_variant: str = "none",
        ebm_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.spatial_slots = spatial_slots
        self.drega_variant = drega_variant

        w = base_width
        feat_dim = w * 8
        self.prep = _conv_bn_gelu(3, w, pool=False)
        self.layer1 = _conv_bn_gelu(w, w * 2, pool=True)
        self.res1 = nn.Sequential(_conv_bn_gelu(w * 2, w * 2), _conv_bn_gelu(w * 2, w * 2))
        self.layer2 = _conv_bn_gelu(w * 2, w * 4, pool=True)
        self.layer3 = _conv_bn_gelu(w * 4, feat_dim, pool=True)
        self.res3 = nn.Sequential(_conv_bn_gelu(feat_dim, feat_dim), _conv_bn_gelu(feat_dim, feat_dim))
        self.pool = nn.AdaptiveAvgPool2d(1)

        if spatial_slots:
            self.slot_attn = nn.Conv2d(feat_dim, num_slots, kernel_size=1)
            self.slot_proj_w = nn.Parameter(torch.empty(num_slots, slot_dim, feat_dim))
            self.slot_proj_b = nn.Parameter(torch.zeros(num_slots, slot_dim))
            for k in range(num_slots):
                nn.init.kaiming_uniform_(self.slot_proj_w[k], a=5**0.5)
            self.latent: FactorizedLatent | None = None
        else:
            self.slot_attn = None
            self.register_parameter("slot_proj_w", None)
            self.register_parameter("slot_proj_b", None)
            self.latent = FactorizedLatent(feat_dim, num_slots, slot_dim, mode="learned")

        self.classifier = nn.Linear(num_slots * slot_dim, num_classes)
        self.ebm_head: BilinearEnergyHead | None = (
            BilinearEnergyHead(num_slots, slot_dim, normalize=ebm_normalize) if drega_variant == "ebm" else None
        )

    def forward_with_taps(self, x: Tensor) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Return (logits, slots[B, K, D], (tap1_pooled[B, C1], tap2_pooled[B, C2]))."""
        out = self.prep(x)
        out = self.layer1(out)
        out = out + self.res1(out)
        tap1 = out.mean(dim=(-2, -1))

        out = self.layer2(out)
        tap2 = out.mean(dim=(-2, -1))

        out = self.layer3(out)
        out = out + self.res3(out)

        if self.spatial_slots:
            assert self.slot_attn is not None and self.slot_proj_w is not None and self.slot_proj_b is not None
            b, c, h, w = out.shape
            attn_logits = self.slot_attn(out).view(b, self.num_slots, h * w)
            attn_weights = F.softmax(attn_logits, dim=-1)  # [B, K, HW]
            flat_feat = out.view(b, c, h * w)  # [B, C, HW]
            pooled_slots = torch.einsum("bkn,bcn->bkc", attn_weights, flat_feat)
            slots = torch.einsum("bkc,kdc->bkd", pooled_slots, self.slot_proj_w) + self.slot_proj_b
        else:
            assert self.latent is not None
            slots = self.latent(self.pool(out).flatten(1))

        logits = self.classifier(slots.reshape(slots.shape[0], -1))
        return logits, slots, (tap1, tap2)

    def projection_weight(self) -> Tensor | None:
        if self.spatial_slots:
            return self.slot_proj_w
        return self.latent.weight if self.latent is not None else None

    def classify_slots(self, slots: Tensor) -> Tensor:
        return self.classifier(slots.reshape(slots.shape[0], -1))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        logits, slots, _ = self.forward_with_taps(x)
        return logits, slots


class SpatialSlotTapHead(nn.Module):
    """Pre-GAP spatial attention slot extractor + cosine bilinear energy head for any conv stage."""

    def __init__(self, in_channels: int, num_slots: int, slot_dim: int, ebm_normalize: bool = True) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.slot_attn = nn.Conv2d(in_channels, num_slots, kernel_size=1)
        self.proj_w = nn.Parameter(torch.empty(num_slots, slot_dim, in_channels))
        self.proj_b = nn.Parameter(torch.zeros(num_slots, slot_dim))
        for k in range(num_slots):
            nn.init.kaiming_uniform_(self.proj_w[k], a=5**0.5)
        self.ebm = BilinearEnergyHead(num_slots, slot_dim, normalize=ebm_normalize)

    def forward(self, feat_map: Tensor) -> Tensor:
        b, c, h, w = feat_map.shape
        attn = F.softmax(self.slot_attn(feat_map).view(b, self.num_slots, h * w), dim=-1)
        pooled = torch.einsum("bkn,bcn->bkc", attn, feat_map.view(b, c, h * w))
        return torch.einsum("bkc,kdc->bkd", pooled, self.proj_w) + self.proj_b


class MultiLayerDREGAResNet9(nn.Module):
    """ResNet-9 supporting hierarchical Spatial-Slot DREGA at any subset of stages (1, 2, 3)."""

    def __init__(
        self,
        num_classes: int = 10,
        drega_stages: tuple[int, ...] = (3,),
        num_slots: int = 8,
        base_width: int = 32,
        ebm_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.drega_stages = tuple(sorted(drega_stages))
        self.num_slots = num_slots

        w = base_width
        c1, c2, c3 = w * 2, w * 4, w * 8
        self.prep = _conv_bn_gelu(3, w, pool=False)
        self.layer1 = _conv_bn_gelu(w, c1, pool=True)
        self.res1 = nn.Sequential(_conv_bn_gelu(c1, c1), _conv_bn_gelu(c1, c1))
        self.layer2 = _conv_bn_gelu(c1, c2, pool=True)
        self.layer3 = _conv_bn_gelu(c2, c3, pool=True)
        self.res3 = nn.Sequential(_conv_bn_gelu(c3, c3), _conv_bn_gelu(c3, c3))
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.stage_heads = nn.ModuleDict()
        final_total_dim = 512
        inter_total_dim = 256
        stage_specs = {
            1: (c1, inter_total_dim // num_slots),
            2: (c2, inter_total_dim // num_slots),
            3: (c3, final_total_dim // num_slots),
        }
        for stage in self.drega_stages:
            in_ch, s_dim = stage_specs[stage]
            self.stage_heads[str(stage)] = SpatialSlotTapHead(in_ch, num_slots, s_dim, ebm_normalize=ebm_normalize)

        if 3 in self.drega_stages:
            self.fallback_latent: FactorizedLatent | None = None
        else:
            self.fallback_latent = FactorizedLatent(c3, num_slots, final_total_dim // num_slots, mode="learned")
        self.classifier = nn.Linear(final_total_dim, num_classes)

    def forward_stages(self, x: Tensor) -> tuple[Tensor, dict[int, Tensor], tuple[Tensor, Tensor, Tensor]]:
        """Return (logits, active_stage_slots{stage: [B,K,D]}, (tap1, tap2, final_slots))."""
        f1 = self.layer1(self.prep(x))
        f1 = f1 + self.res1(f1)
        tap1 = f1.mean(dim=(-2, -1))

        f2 = self.layer2(f1)
        tap2 = f2.mean(dim=(-2, -1))

        f3 = self.layer3(f2)
        f3 = f3 + self.res3(f3)

        stage_slots: dict[int, Tensor] = {}
        stage_maps = {1: f1, 2: f2, 3: f3}
        for stage in self.drega_stages:
            stage_slots[stage] = self.stage_heads[str(stage)](stage_maps[stage])

        if 3 in stage_slots:
            final_slots = stage_slots[3]
        else:
            assert self.fallback_latent is not None
            final_slots = self.fallback_latent(self.pool(f3).flatten(1))

        logits = self.classifier(final_slots.reshape(final_slots.shape[0], -1))
        return logits, stage_slots, (tap1, tap2, final_slots)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        logits, _, (_, _, final_slots) = self.forward_stages(x)
        return logits, final_slots


def pgd_linf_attack(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    eps_pixel: float,
    steps: int,
    cifar_std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616),
    cifar_mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465),
) -> tuple[Tensor, float]:
    """White-box L_inf FGSM (steps=1) / PGD-k attack in normalized CIFAR tensor space.

    Returns:
        (adversarial_images, mean_input_gradient_l2_norm_on_clean_images)
    """
    model.eval()
    std = torch.tensor(cifar_std, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    mean = torch.tensor(cifar_mean, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    eps = eps_pixel / std
    lo = (0.0 - mean) / std
    hi = (1.0 - mean) / std

    # Measure clean input gradient norm as local Lipschitz smoothness diagnostic.
    x_clean = images.detach().clone().requires_grad_(True)
    logits_clean, _ = model(x_clean)
    loss_clean = F.cross_entropy(logits_clean, labels)
    grad_clean = torch.autograd.grad(loss_clean, x_clean)[0]
    grad_norm = grad_clean.flatten(1).norm(p=2, dim=-1).mean().item()

    if steps == 1:
        adv = torch.clamp(images + eps * grad_clean.sign(), min=lo, max=hi).detach()
        return adv, grad_norm

    step_size = eps * (2.0 / steps)
    delta = torch.empty_like(images).uniform_(-1.0, 1.0) * eps
    adv = torch.clamp(images + delta, min=lo, max=hi).detach()
    for _ in range(steps):
        adv.requires_grad_(True)
        logits, _ = model(adv)
        loss = F.cross_entropy(logits, labels)
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv.detach() + step_size * grad.sign()
        adv = torch.max(torch.min(adv, images + eps), images - eps)
        adv = torch.clamp(adv, min=lo, max=hi)
    return adv.detach(), grad_norm
