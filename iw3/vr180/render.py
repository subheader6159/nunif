"""Stereo rendering of a source frame into per-eye 180x180 equirectangular images.

The source frame is treated as a pinhole view seen from the midpoint between the eyes (cyclopean view)
with display focal length `focal`. Each eye is the same pinhole camera translated horizontally, so the
eye view is a horizontal warp of the source. iw3's MLBW stereo model predicts that warp as a few layers of
(horizontal offset, blend weight) fields. The fields are sampled at the equirectangular pixel positions and
the source color is resampled only once.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nunif.device import autocast
from nunif.utils.ui import TorchHubDir

from ..backward_warp import make_input_tensor
from ..hub_dir import HUB_MODEL_DIR
from ..stereo_model_factory import get_mlbw_divergence_level, load_mlbw_model

STEREO_MODELS = ("mlbw_l2", "mlbw_l4")


@dataclass(frozen=True)
class HoleSettings:
    # Adjacent source pixels farther apart than this after warping (in depth-map pixels) leave a hole between them
    span: float = 1.5
    # Adjacent source pixels landing farther apart than this (in depth-map pixels) are stretched: they do not count as
    # covering the pixels between them, and source pixels stretched on both sides do not count at all. These are the
    # pixels of a depth edge, which the stereo model smears across the disocclusion. Large values: off
    stretch: float = 1.25
    # Holes narrower than this (in depth-map pixels) are ignored. Thin structures such as hair strands leave
    # many small holes that the stereo model fills well, and inpainting them would erase the strands
    min_width: int = 5
    # Minimum hole coverage of an output pixel to be inpainted
    threshold: float = 0.1
    # Inpainting mask dilation in output pixels
    dilation: int = 1
    # Extra dilation toward the background side, to also replace the streaks the stereo model leaves there
    background_dilation: int = 4


@dataclass(frozen=True)
class RenderGeometry:
    src_h: int
    src_w: int
    fov_deg: float
    eye_size: int
    supersample: int
    edge_feather: float
    # Camera tilt in degrees, > 0 looking down: the picture is shown below eye level, and the eyes stay level
    pitch: float = 0.0

    @property
    def focal(self) -> float:
        """Display focal length in source pixels."""
        return (self.src_w / 2) / math.tan(math.radians(self.fov_deg) / 2)


@dataclass
class SampleGrid:
    y0: int
    y1: int
    x0: int
    x1: int
    # Supersampled sample positions inside the bounding box, as align_corners=True source coordinates
    grid: torch.Tensor  # (1, Hs, Ws, 2)
    alpha: torch.Tensor  # (1, h, w) window alpha after downsampling


_GRID_CACHE: dict[tuple[RenderGeometry, torch.device], SampleGrid] = {}


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def _source_coords(
    lon: torch.Tensor, lat: torch.Tensor, geom: RenderGeometry
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Source coordinates u, v of the rays of equirect pixels (lon, lat), and where the ray is in front of the camera.
    Rays behind it get coordinates far outside the picture."""
    f = geom.focal
    H, W = geom.src_h, geom.src_w
    if geom.pitch == 0.0:
        # Ray directions are restricted to the front hemisphere by the bounding box
        u = torch.tan(lon) * f + W / 2
        v = torch.tan(lat) / torch.cos(lon) * f + H / 2
        return u, v, torch.ones_like(u, dtype=torch.bool)
    p = math.radians(geom.pitch)
    x, y, z = lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()
    # World to camera: the camera looks down by `pitch`
    ry = math.cos(p) * y - math.sin(p) * z
    rz = math.sin(p) * y + math.cos(p) * z
    front = rz > 1e-6
    rz = rz.clamp(min=1e-6)
    u = torch.where(front, x / rz * f + W / 2, torch.full_like(x, -10.0 * W))
    v = torch.where(front, ry / rz * f + H / 2, torch.full_like(x, -10.0 * H))
    return u, v, front


def get_sample_grid(geom: RenderGeometry, device: torch.device) -> SampleGrid:
    key = (geom, device)
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached

    E, ss = geom.eye_size, geom.supersample
    f = geom.focal
    H, W = geom.src_h, geom.src_w
    lon_max = math.atan((W / 2) / f)
    lat_max = math.atan((H / 2) / f)
    deg_per_px = math.pi / E

    def pixel_range(max_angle: float) -> tuple[int, int]:
        lo = math.floor((0.5 - max_angle / math.pi) * E) - 2
        hi = math.ceil((0.5 + max_angle / math.pi) * E) + 2
        return max(lo, 0), min(hi, E)

    if geom.pitch == 0.0:
        x0, x1 = pixel_range(lon_max)
        y0, y1 = pixel_range(lat_max)
    else:
        # Bounding box of the pixels that show the picture, from a coarse grid
        step = 8
        t = (torch.arange(0, E, step, device=device, dtype=torch.float64) + 0.5) * deg_per_px - math.pi / 2
        clat, clon = torch.meshgrid(t, t, indexing="ij")
        cu, cv, front = _source_coords(clon, clat, geom)
        inside = front & (cu >= 0) & (cu <= W) & (cv >= 0) & (cv <= H)
        if not bool(inside.any()):
            raise ValueError("the picture is not in view at this pitch")
        rows = torch.nonzero(inside.any(dim=1)).flatten()
        cols = torch.nonzero(inside.any(dim=0)).flatten()
        y0, y1 = max(int(rows[0]) * step - 2 * step, 0), min((int(rows[-1]) + 1) * step + 2 * step, E)
        x0, x1 = max(int(cols[0]) * step - 2 * step, 0), min((int(cols[-1]) + 1) * step + 2 * step, E)
    xs = torch.arange(x0 * ss, x1 * ss, device=device, dtype=torch.float64)
    ys = torch.arange(y0 * ss, y1 * ss, device=device, dtype=torch.float64)
    lon = ((xs + 0.5) / ss) * deg_per_px - math.pi / 2
    lat = ((ys + 0.5) / ss) * deg_per_px - math.pi / 2
    lat, lon = torch.meshgrid(lat, lon, indexing="ij")
    # u, v: source coordinates where 0 and W (H) are the outer edges of the border pixels
    u, v, front = _source_coords(lon, lat, geom)

    feather = max(geom.edge_feather * W, 1e-3)
    alpha = _smoothstep(torch.minimum(u, W - u) / feather) * _smoothstep(torch.minimum(v, H - v) / feather)
    alpha = alpha * front
    alpha = F.avg_pool2d(alpha[None, None].float(), ss)[0]

    gx = (u - 0.5) / max(W - 1, 1) * 2 - 1
    gy = (v - 0.5) / max(H - 1, 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1).float().unsqueeze(0)

    result = SampleGrid(y0=y0, y1=y1, x0=x0, x1=x1, grid=grid, alpha=alpha)
    if len(_GRID_CACHE) >= 4:
        _GRID_CACHE.clear()
    _GRID_CACHE[key] = result
    return result


def mlbw_divergence(max_shift: float, src_h: int, src_w: int) -> float:
    """iw3 divergence value whose per-eye shift at depth=1 is `max_shift` source pixels."""
    return max_shift / (0.5 * 0.01 * max(src_h, src_w))


def shift_fields(delta: torch.Tensor, sign: float, src_w: int) -> torch.Tensor:
    """Single-layer warp fields for a plain geometric shift.

    delta: (h, w) per-eye shift in source pixels. Returns (1, 2, h, w).
    """
    offset = sign * delta * (2.0 / max(src_w - 1, 1))
    return torch.stack([offset, torch.ones_like(offset)]).unsqueeze(0)


class MLBWWarper:
    """Per-eye warp fields from iw3's MLBW stereo model, driven by an explicit disparity map."""

    def __init__(self, method: str, device: torch.device):
        if method not in STEREO_MODELS:
            raise ValueError(method)
        self.method = method
        self.device = device
        self.models: dict[int, torch.nn.Module] = {}

    def get_model(self, divergence: float) -> torch.nn.Module:
        level = get_mlbw_divergence_level(divergence)
        model = self.models.get(level)
        if model is None:
            device_id = (self.device.index or 0) if self.device.type == "cuda" else -1
            with TorchHubDir(HUB_MODEL_DIR):
                model = load_mlbw_model(self.method, divergence=divergence, device_id=device_id)
            self.models[level] = model
        return model

    @torch.inference_mode()
    def fields(self, depth: torch.Tensor, divergence: float, sign: float) -> torch.Tensor:
        """depth: (h, w) per-eye shift normalized to [0, 1] by the shift at `divergence`.
        sign: -1 for the left eye, +1 for the right eye.
        Returns (1, 2L, h, w): L horizontal offsets in normalized align_corners=True units, then L weights.
        """
        model = self.get_model(divergence)
        h, w = depth.shape
        x = make_input_tensor(None, depth.unsqueeze(0), divergence, 0.0, image_width=max(h, w)).unsqueeze(0)
        if sign > 0:
            # The model synthesizes the left view; the right view is synthesized from the mirrored input
            x = x.flip(-1)
        with autocast(device=self.device):
            delta, weight = model(x)
        delta = delta.float() * (1.0 / (w // 2 - 1))
        weight = weight.float()
        if sign > 0:
            delta, weight = -delta.flip(-1), weight.flip(-1)
        return torch.cat([delta, weight], dim=1)


def render_eye(
    color: torch.Tensor,
    fields: torch.Tensor,
    geom: RenderGeometry,
) -> tuple[torch.Tensor, SampleGrid]:
    """Render one eye.

    color: (3, src_h, src_w) source frame
    fields: (1, 2L, h, w) warp fields (see MLBWWarper.fields)
    Returns color (3, h, w) inside the bounding box of the window.
    """
    sg = get_sample_grid(geom, color.device)
    num_layers = fields.shape[1] // 2
    f = F.grid_sample(fields, sg.grid, mode="bilinear", padding_mode="border", align_corners=True)
    mode = "bicubic" if color.device.type != "mps" else "bilinear"
    src = color.unsqueeze(0)
    out = torch.zeros((1, color.shape[0], *sg.grid.shape[1:3]), device=color.device, dtype=torch.float32)
    for i in range(num_layers):
        grid = sg.grid.clone()
        grid[..., 0] += f[:, i]
        out += F.grid_sample(src, grid, mode=mode, padding_mode="border", align_corners=True) * f[:, num_layers + i]
    out = F.avg_pool2d(out, geom.supersample)[0]
    return out.clamp(0, 1), sg


def hole_mask(delta: torch.Tensor, sign: float, settings: HoleSettings) -> torch.Tensor:
    """Disocclusion mask of one eye in eye-image space.

    delta: (h, w) per-eye shift in depth-map pixels; content moves by -sign * delta.
    Returns (h, w), 1 where no source pixel lands, or where only stretched source lands (settings.stretch): at a
    depth edge, the depth map ramps over a few pixels, and the pixels on the ramp (a blend of foreground and
    background) are spread across the disocclusion. They would otherwise break it into gaps narrower than min_width.
    """
    h, w = delta.shape
    device = delta.device
    t = torch.arange(w, device=device, dtype=delta.dtype).expand(h, w) - sign * delta
    row_base = (torch.arange(h, device=device) * w).view(h, 1)
    covered = torch.zeros((h * w,), device=device, dtype=torch.bool)

    t0, t1 = t[:, :-1], t[:, 1:]
    gap = t1 - t0
    stretched = gap > settings.stretch
    # Source pixels with stretched neighbors on both sides are on a depth ramp and do not count as coverage
    no = torch.zeros((h, 1), device=device, dtype=torch.bool)
    on_ramp = torch.cat([no, stretched], dim=1) & torch.cat([stretched, no], dim=1)
    j = torch.round(t).long()
    ok = (j >= 0) & (j < w) & ~on_ramp
    covered[(row_base + j.clamp(0, w - 1))[ok]] = True

    continuous = (gap.abs() <= settings.span) & ~stretched
    lo, hi = torch.minimum(t0, t1), torch.maximum(t0, t1)
    start = torch.ceil(lo)
    for k in range(math.ceil(settings.span) + 1):
        jk = start + k
        valid = continuous & (jk <= hi) & (jk >= 0) & (jk <= w - 1)
        covered[(row_base + jk.long().clamp(0, w - 1))[valid]] = True
    hole = (~covered.view(h, w)).float()[None, None]
    # Horizontal opening
    k = max(settings.min_width, 1)
    left, right = (k - 1) // 2, k // 2
    hole = -F.max_pool2d(-F.pad(hole, (left, right, 0, 0), value=1.0), (1, k), stride=1)
    hole = F.max_pool2d(F.pad(hole, (right, left, 0, 0), value=0.0), (1, k), stride=1)
    return hole[0, 0]


def render_mask(mask: torch.Tensor, geom: RenderGeometry) -> torch.Tensor:
    """mask: (h, w) in eye-image space. Returns (1, h, w) coverage inside the bounding box of the window."""
    sg = get_sample_grid(geom, mask.device)
    m = F.grid_sample(mask[None, None], sg.grid, mode="bilinear", padding_mode="border", align_corners=True)
    return F.avg_pool2d(m, geom.supersample)[0]


@dataclass
class EyePair:
    left: torch.Tensor  # (3, h, w) window crop
    right: torch.Tensor
    sg: SampleGrid
    left_hole: torch.Tensor | None = None  # (1, h, w) disocclusion coverage
    right_hole: torch.Tensor | None = None
    # Source view rendered into the window without disparity, for inpainting models that need it
    center: torch.Tensor | None = None
    # Soft depth edge layers (4, h, w), composited over the eyes after inpainting (see layers.py)
    left_fg: torch.Tensor | None = None
    right_fg: torch.Tensor | None = None
    shot: int = 0
    # Window alpha (1, h, w) of each eye (see eye_alpha). None: SampleGrid.alpha
    left_alpha: torch.Tensor | None = None
    right_alpha: torch.Tensor | None = None
    # Surround drift compensation (equirect pixels) and exposure gain for this frame
    surround_shift: tuple[float, float] = (0.0, 0.0)
    surround_gain: torch.Tensor | None = None


def eye_alpha(fields: torch.Tensor, geom: RenderGeometry) -> torch.Tensor:
    """Window alpha (1, h, w) of one eye: like SampleGrid.alpha, but at the positions the eye samples the source at.

    Near the side of the picture an eye samples beyond its edge (the warp shifts the picture sideways), where there is
    only the edge pixel repeated: a streak along the border. There the window is transparent."""
    sg = get_sample_grid(geom, fields.device)
    H, W = geom.src_h, geom.src_w
    num_layers = fields.shape[1] // 2
    f = F.grid_sample(fields, sg.grid, mode="bilinear", padding_mode="border", align_corners=True)
    feather = max(geom.edge_feather * W, 1e-3)
    gx, gy = sg.grid[..., 0], sg.grid[..., 1]
    v = (gy + 1) / 2 * max(H - 1, 1) + 0.5
    vertical = _smoothstep(torch.minimum(v, H - v) / feather)
    alpha = torch.zeros_like(gx)
    for i in range(num_layers):
        u = (gx + f[:, i] + 1) / 2 * max(W - 1, 1) + 0.5
        alpha = alpha + _smoothstep(torch.minimum(u, W - u) / feather) * f[:, num_layers + i]
    alpha = (alpha * vertical).clamp(0, 1)[None]
    return torch.minimum(F.avg_pool2d(alpha, geom.supersample)[0], sg.alpha)


def compose_sbs_over(
    left: torch.Tensor,
    right: torch.Tensor,
    sg: SampleGrid,
    under_left: torch.Tensor,
    under_right: torch.Tensor,
    left_alpha: torch.Tensor | None = None,
    right_alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    """Blend both eyes' window crops over full 180x180 eye images (3, E, E). Returns the side-by-side frame."""
    E = under_left.shape[-1]
    out = torch.cat([under_left, under_right], dim=-1).float()
    for crop, x0, a in ((left, sg.x0, left_alpha), (right, E + sg.x0, right_alpha)):
        a = sg.alpha if a is None else a.to(out.device).float()
        x1 = x0 + (sg.x1 - sg.x0)
        out[:, sg.y0 : sg.y1, x0:x1] = torch.lerp(out[:, sg.y0 : sg.y1, x0:x1], crop.float(), a)
    return out


def compose_sbs(
    left: torch.Tensor,
    right: torch.Tensor,
    sg: SampleGrid,
    eye_size: int,
    left_alpha: torch.Tensor | None = None,
    right_alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    """Place both eyes' window crops into a full side-by-side 180x180 frame."""
    C = left.shape[0]
    out = torch.zeros((C, eye_size, eye_size * 2), device=left.device, dtype=torch.float32)
    la = sg.alpha if left_alpha is None else left_alpha.to(out.device).float()
    ra = sg.alpha if right_alpha is None else right_alpha.to(out.device).float()
    out[:, sg.y0 : sg.y1, sg.x0 : sg.x1] = left.float() * la
    out[:, sg.y0 : sg.y1, eye_size + sg.x0 : eye_size + sg.x1] = right.float() * ra
    return out
