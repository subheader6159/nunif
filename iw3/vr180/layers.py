"""Soft subject edges (hair, motion blur) as a separate foreground layer.

A depth map has one depth per pixel, but at a soft edge a pixel is a blend of the subject and the background. Warped
with one depth, such pixels are either smeared across the disocclusion or, when it is inpainted, cut off. Here the
subject's alpha matte (see matting.py) splits the pixels along the subject's outline into a foreground color with an
alpha and a background color. The base render, made from the frame with the foreground part replaced by the
background, is covered with the foreground layer, warped by the same stereo model with the subject's depth extended
over its soft edge. Away from the outline the
frame is used as it is.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class MatteLayerSettings:
    # The matte's transition is narrowed to [low, high]: a soft matte otherwise carries background with the subject
    # (a haze around it)
    low: float = 0.3
    high: float = 0.7
    # Matte values at or above this are the solid subject
    solid: float = 0.95
    # ... at or below this, background
    clear: float = 0.02
    # The layer covers the soft part of the matte and this far into the solid subject (source pixels at 2048 width)
    inner_width: int = 8
    # Radius over which background colors are averaged (source pixels at 2048 width)
    color_radius: int = 48
    # Radius over which the subject's depth is extended to its soft edge (depth-map pixels at 512 width)
    depth_radius: int = 16


def _box_mean(x: torch.Tensor, weight: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    k = 2 * r + 1
    num = F.avg_pool2d(x * weight, k, stride=1, padding=r, count_include_pad=False)
    den = F.avg_pool2d(weight, k, stride=1, padding=r, count_include_pad=False)
    return num / den.clamp(min=1e-4), den


def _fill_mean(x: torch.Tensor, weight: torch.Tensor, r: int, levels: int = 6) -> torch.Tensor:
    """Local mean of x over the weighted pixels within radius r; where there are none, from coarser levels
    (radius r, 2r, 4r, ...), so that every pixel gets the color of the nearest weighted region."""
    out, den = _box_mean(x, weight, r)
    size = x.shape[-2:]
    xs, ws = x * weight, weight
    for _ in range(levels):
        if bool((den > 0.05).all()) or min(xs.shape[-2:]) < 2 * r + 1:
            break
        xs, ws = F.avg_pool2d(xs, 2, ceil_mode=True), F.avg_pool2d(ws, 2, ceil_mode=True)
        coarse, coarse_den = _box_mean(xs / ws.clamp(min=1e-6), (ws > 1e-6).float() * ws, r)
        coarse = F.interpolate(coarse, size=size, mode="bilinear", align_corners=False)
        coarse_den = F.interpolate(coarse_den, size=size, mode="bilinear", align_corners=False)
        t = (den / 0.05).clamp(0, 1)
        out = out * t + coarse * (1 - t)
        den = torch.maximum(den, coarse_den)
    return out


def _erode(x: torch.Tensor, r: int) -> torch.Tensor:
    return -F.max_pool2d(-x, 2 * r + 1, stride=1, padding=r)


def matte_layer(
    color: torch.Tensor, delta: torch.Tensor, matte: torch.Tensor, settings: MatteLayerSettings
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Foreground layer along the subject's outline.

    color: (3, H, W) source frame in [0, 1]; delta: (h, w) per-eye shift in source pixels (the depth map);
    matte: (H, W) subject alpha.
    Returns the layer (4, H, W): premultiplied color and alpha; its per-eye shift (h, w) in source pixels (the
    depth map with the subject's depth extended over its soft edge, to warp the layer like the base render); and the
    frame for the base render (3, H, W), with the layer's part replaced by the estimated background, so that the
    subject's soft edge is not drawn a second time at the background's depth.
    """
    H, W = color.shape[-2:]
    h, w = delta.shape
    s = W / 2048
    c = color[None].float()
    t = ((matte[None, None].float() - settings.low) / (settings.high - settings.low)).clamp(0, 1)
    a = t * t * (3 - 2 * t)
    solid = (a >= settings.solid).float()

    # Coverage: 1 on the soft part, fading out inside the solid subject, where the base render is used
    r_in = max(round(settings.inner_width * s), 1)
    deep = _erode(solid, r_in)
    coverage = (1 - F.avg_pool2d(deep, 2 * r_in + 1, stride=1, padding=r_in, count_include_pad=False)).clamp(0, 1)
    coverage = coverage * (a > settings.clear).float()

    # Background color near the outline, at half resolution
    half = (max(H // 2, 1), max(W // 2, 1))
    small = F.interpolate(c, size=half, mode="area")
    a_small = F.interpolate(a, size=half, mode="area")
    r_c = max(round(settings.color_radius * s / 2), 1)
    bg = _fill_mean(small, (a_small <= settings.clear).float(), r_c)
    bg = F.interpolate(bg, size=(H, W), mode="bilinear", align_corners=False)

    # Premultiplied foreground: the pixel minus its background part
    fg_premul = torch.minimum((c - (1 - a) * bg).clamp(min=0), a.expand_as(c))

    # Subject depth, extended from the solid subject over its soft edge
    solid_d = (F.interpolate(solid, size=(h, w), mode="area") > 0.5).float()
    r_d = max(round(settings.depth_radius * w / 512), 1)
    d = delta[None, None].float()
    # The subject's own depth where it is solid (so that the layer lines up with the base render), extended from the
    # nearest solid pixels over the soft edge
    d_fg = torch.where(solid_d > 0, d, _fill_mean(d, solid_d, 1))
    _, weight = _box_mean(d, solid_d, r_d)
    reach = (weight > 1e-3).float()
    coverage = coverage * (F.interpolate(reach, size=(H, W), mode="bilinear", align_corners=False) > 0.5).float()

    layer = torch.cat([fg_premul, a], dim=1) * coverage
    base = (c - layer[:, :3] + layer[:, 3:4] * bg).clamp(0, 1)
    return layer[0], d_fg[0, 0], base[0]


def composite(eye: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
    """eye: (3, h, w); layer: (4, h, w) premultiplied color and alpha, both in the eye's window crop."""
    layer = layer.to(eye.dtype)
    return (eye * (1 - layer[3:4]) + layer[:3]).clamp(0, 1)
