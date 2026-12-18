"""Generate synthetic displacements and sensor degradations for paired images."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def make_base_grid(batch_size: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return an (x, y) coordinate grid of shape (B, 2, H, W) in pixels."""
    ys = torch.arange(height, device=device, dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)  # (1, 2, H, W)
    return grid.expand(batch_size, -1, -1, -1)


def warp_with_flow(img: torch.Tensor, flow_px: torch.Tensor, padding_mode: str = "border") -> torch.Tensor:
    """
    Warp an image/feature tensor `img` (B, C, H, W) using a pixel-space displacement field `flow_px` (B, 2, H, W).
    flow_px[:, 0] is dx (horizontal shift in pixels), flow_px[:, 1] is dy (vertical shift in pixels).
    """
    b, _, h, w = img.shape
    base_grid = make_base_grid(b, h, w, img.device, img.dtype)
    sample_coords = base_grid + flow_px  # (B, 2, H, W)

    norm_x = 2.0 * sample_coords[:, 0] / max(w - 1, 1) - 1.0
    norm_y = 2.0 * sample_coords[:, 1] / max(h - 1, 1) - 1.0
    norm_grid = torch.stack([norm_x, norm_y], dim=-1)  # (B, H, W, 2)

    return F.grid_sample(img, norm_grid, mode="bilinear", padding_mode=padding_mode, align_corners=True)


def generate_smooth_deformation_field(
    batch_size: int,
    height: int,
    width: int,
    max_shift_px: float = 22.0,
    coarse_grid_size: int = 4,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    min_trans_ratio: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct smooth displacement fields combining:
      1) Polar-sampled global translation,
      2) Random global 2D rotation (angle limited by image size and shift scale),
      3) Random anisotropic scaling and mild shear,
      4) Random 4x4 non-rigid bicubic elastic control grid (local parallax / lens distortion).

    Returns:
      - forward_deform: warps clean aligned image -> unaligned observation
      - gt_restore_flow: sampled target displacement field warping unaligned observation -> aligned frame
    """
    ys = torch.arange(height, device=device, dtype=dtype) - 0.5 * (height - 1)
    xs = torch.arange(width, device=device, dtype=dtype) - 0.5 * (width - 1)
    cy, cx = torch.meshgrid(ys, xs, indexing="ij")
    cx = cx.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    cy = cy.unsqueeze(0).unsqueeze(0)
    r_diag = max(0.5 * math.hypot(height, width), 1.0)
    sev_scale = max(max_shift_px / 18.0, 1.0)

    # 1) Global translation in polar coordinates
    phi = torch.rand((batch_size, 1, 1, 1), device=device, dtype=dtype) * (2.0 * math.pi)
    rad = (min_trans_ratio + torch.rand((batch_size, 1, 1, 1), device=device, dtype=dtype) * (0.70 - min_trans_ratio)) * max_shift_px
    tx = rad * torch.cos(phi)
    ty = rad * torch.sin(phi)

    # 2) Random global rotation (resolution-consistent corner shift <= 0.80 * max_shift_px, angle <= 5.5 deg * sev_scale)
    max_angle_rad = math.radians(min(5.5 * sev_scale, 8.5))
    theta_max = min(0.80 * max_shift_px / r_diag, max_angle_rad)
    theta = (torch.rand((batch_size, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * theta_max

    # 3) Random anisotropic scale & mild shear
    scale_max = min(0.25 * max_shift_px / r_diag, min(0.04 * sev_scale, 0.06))
    shear_max = min(0.20 * max_shift_px / r_diag, min(0.025 * sev_scale, 0.04))
    sx = 1.0 + (torch.rand((batch_size, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * scale_max
    sy = 1.0 + (torch.rand((batch_size, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * scale_max
    shx = (torch.rand((batch_size, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * shear_max
    shy = (torch.rand((batch_size, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * shear_max

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    m11 = cos_t * sx - sin_t * shy - 1.0
    m12 = cos_t * shx - sin_t * sy
    m21 = sin_t * sx + cos_t * shy
    m22 = sin_t * shx + cos_t * sy - 1.0

    aff_dx = tx + m11 * cx + m12 * cy
    aff_dy = ty + m21 * cx + m22 * cy
    affine_flow = torch.cat([aff_dx, aff_dy], dim=1)

    # 4) Random 4x4 elastic bicubic control grid (non-rigid parallax / lens distortion)
    coarse_flow = (torch.rand((batch_size, 2, coarse_grid_size, coarse_grid_size), device=device, dtype=dtype) * 2.0 - 1.0) * (0.45 * max_shift_px)
    coarse_flow[:, :, 0, :] *= 0.30
    coarse_flow[:, :, -1, :] *= 0.30
    coarse_flow[:, :, :, 0] *= 0.30
    coarse_flow[:, :, :, -1] *= 0.30

    elastic_flow = F.interpolate(coarse_flow, size=(height, width), mode="bicubic", align_corners=True)
    gt_restore_flow = affine_flow + elastic_flow

    # Approximate inverse flow via 4-step fixed-point iteration: forward_deform(p) = -gt_restore_flow(p + forward_deform(p))
    forward_deform = -gt_restore_flow
    for _ in range(4):
        forward_deform = -warp_with_flow(gt_restore_flow, forward_deform)

    return forward_deform, gt_restore_flow


def synthesize_ir_degradation(ir_clean: torch.Tensor, severity: float = 1.0) -> torch.Tensor:
    """
    Moving-source degradation:
      - Non-uniformity column/row stripe noise
      - Thermal Gaussian noise
      - Optional mild optical blur
    """
    b, _, h, w = ir_clean.shape
    out = ir_clean.clone()

    # 1) Thermal column & row stripe noise
    col_stripe = torch.randn((b, 1, 1, w), device=ir_clean.device, dtype=ir_clean.dtype) * (0.03 * severity)
    row_stripe = torch.randn((b, 1, h, 1), device=ir_clean.device, dtype=ir_clean.dtype) * (0.015 * severity)
    out = out + col_stripe + row_stripe

    # 2) Thermal Gaussian sensor noise
    gauss_noise = torch.randn_like(out) * (0.035 * severity)
    out = out + gauss_noise

    # 3) Mild thermal halo blur on 50% of samples
    mask_blur = (torch.rand((b, 1, 1, 1), device=ir_clean.device, dtype=ir_clean.dtype) < 0.5).float()
    blurred = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
    out = mask_blur * blurred + (1.0 - mask_blur) * out

    return torch.clamp(out, 0.0, 1.0)


def synthesize_vis_degradation(vis_clean: torch.Tensor, severity: float = 1.0, dark_prob: float = 1.0) -> torch.Tensor:
    """
    Fixed-source degradation:
      - Low-light illumination drop (independently triggered with `dark_prob`) and signal-dependent noise
      - Defocus blur
    """
    b, _, h, w = vis_clean.shape
    out = vis_clean.clone()

    # 1) Random low-light darkening or exposure shift (decoupled from noise/blur when dark_prob < 1.0)
    gamma = 1.0 + torch.rand((b, 1, 1, 1), device=vis_clean.device, dtype=vis_clean.dtype) * (1.2 * severity)
    darkened = torch.pow(torch.clamp(out, 1e-4, 1.0), gamma)
    if dark_prob < 0.999:
        mask_dark = (torch.rand((b, 1, 1, 1), device=vis_clean.device, dtype=vis_clean.dtype) < dark_prob).float()
        out = mask_dark * darkened + (1.0 - mask_dark) * out
    else:
        out = darkened

    # 2) Signal-dependent shot + read noise
    noise_level = 0.04 * severity
    shot_read_noise = torch.randn_like(out) * torch.sqrt(0.01 + out * 0.05) * noise_level * 4.0
    out = out + shot_read_noise

    # 3) Spatially varying defocus
    smooth_mask = F.interpolate(
        torch.rand((b, 1, 4, 4), device=vis_clean.device, dtype=vis_clean.dtype),
        size=(h, w),
        mode="bicubic",
        align_corners=True,
    )
    smooth_mask = (smooth_mask > 0.6).float()
    smooth_mask = F.avg_pool2d(F.pad(smooth_mask, (3, 3, 3, 3), mode="reflect"), kernel_size=7, stride=1)
    vis_blur = F.avg_pool2d(F.pad(out, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
    out = (1.0 - 0.6 * smooth_mask) * out + (0.6 * smooth_mask) * vis_blur

    return torch.clamp(out, 0.0, 1.0)
