"""Background plate of a shot from a static camera: the scene behind everything that moves in front of it.

A disocclusion shows background that the frame does not have. An inpainting model has to invent it again for every
frame and every eye, so it comes out soft and keeps changing. With a static camera the background does not change,
so it is put together once per shot, in two layers:

- seen: for every pixel, the farthest surface the shot shows there (the median of the frames that show it)
- cleared: the seen layer with everything in front of the background removed and filled in once by a still image
  inpainting model (LaMa), and the depth continued smoothly

A hole takes its content from the first layer that shows the surface on the hole's background side and fits the frame
there. The rest (moving background, what the still image model got wrong) is left to the inpainting model.
"""

import hashlib
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from os import path
from typing import Any

import torch
import torch.nn.functional as F

from .inpaint import prepare_mask
from .render import HoleSettings, RenderGeometry, get_sample_grid, hole_mask, render_eye, render_mask
from .surround import push_pull_fill

# TorchScript export of big-lama (advimman/lama), as distributed with IOPaint
LAMA_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
LAMA_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
LAMA_FILE = "big-lama.pt"
LAMA_MULTIPLE = 8

# The plate is compared with the frame over this many depth-map pixels beyond a hole, the nearest ones left out
ERROR_REACH = 4
ERROR_SKIP = 2
# A layer counts as used in the last frame this many depth-map pixels around where it was (the foreground moves)
USED_REACH = 4
# The frame's shading beside a hole is carried this many depth-map pixels into the plate, within this factor
SHADE_FADE = 8
SHADE_LIMIT = 2.0
# Depth-map pixels beside a hole on its background side that the plate also replaces: the streaks the warp leaves there
PLATE_MARGIN = 6


@dataclass(frozen=True)
class PlateSettings:
    # Sampling rate of the frames the plate is built from
    fps: float = 12.0
    # Samples per shot. Longer shots are sampled more sparsely
    max_frames: int = 128
    # Long side of the plate in pixels (at most the source's)
    size: int = 1536
    # A pixel's background level is its k-th smallest inverse depth over the samples (k > 1 ignores outliers)
    far_rank: int = 3
    # Samples within this relative inverse depth of the background level show the background
    depth_tolerance: float = 0.2
    # Samples are not used within this many depth-map pixels of nearer content (soft outlines, hair)
    edge_margin: int = 4
    # A pixel is used when at least this many samples, and this fraction of them, show its background. Where the
    # background is seen only briefly, the few samples are not enough to tell it from passing hair or shadows
    min_count: int = 3
    min_fraction: float = 0.1
    # Color deviation (0-1) over a pixel's samples above which the background moves there and is not used
    max_spread: float = 0.06
    # Long side of the image the still image model fills. It is trained on small images: at a higher resolution it
    # loses the structure and the colors of a large hole
    fill_size: int = 512
    # Filled content is used up to this fraction of the width away from real background
    fill_reach: float = 0.15
    # A layer may fill a hole where its per-eye shift is within tolerance * shift + offset (source pixels) of the
    # hole's background side
    match_tolerance: float = 0.25
    match_offset: float = 1.5
    # A layer may fill a hole where it fits the frame at the hole's background side at least this well (0-1, see
    # side_error). Worse: the plate does not have what is next to the hole
    max_error: float = 0.05
    # A strip of hole takes a layer when this share of it fits, and keeps it until less than strip_keep does. The
    # change fades over 1 / strip_fade frames
    strip_start: float = 0.6
    strip_keep: float = 0.3
    strip_fade: float = 0.2
    # ... but not where it misses by more than this times max_error
    strip_wrong: float = 2.0
    # The plate takes on the lighting of the frame around a hole: its brightness changes by up to this factor
    max_gain: float = 1.6
    # Share of each frame's own brightness match in the one used (the rest is the last frame's)
    gain_rate: float = 0.03
    # A picture of the scene without the people is used when, aligned to the video, it differs from the background the
    # video shows by at most this much (mean, 0-1)
    max_picture_error: float = 0.04


@dataclass
class PlateLayer:
    color: torch.Tensor  # (3, H, W), any size with the frame's aspect ratio
    invd: torch.Tensor  # (h, w) focal-normalized inverse depth, like the depth model's
    valid: torch.Tensor  # (h, w) 1 where the layer may be used
    _small: torch.Tensor | None = field(default=None, repr=False)

    def small(self, size: tuple[int, int]) -> torch.Tensor:
        """The color (3, h, w) at the size of a depth map."""
        if self._small is None or tuple(self._small.shape[-2:]) != tuple(size):
            self._small = F.adaptive_avg_pool2d(self.color.float()[None], size)[0]
        return self._small


@dataclass
class BackgroundPlate:
    layers: list[PlateLayer]


class PlateSamples:
    """Evenly spaced frames of a shot. When full, every other sample is dropped and the interval doubles."""

    def __init__(self, interval: int, settings: PlateSettings):
        self.interval = max(interval, 1)
        self.settings = settings
        self.colors: list[torch.Tensor] = []  # (3, Hp, Wp) uint8, CPU
        self.depths: list[torch.Tensor] = []  # (h, w) float16, CPU
        self.source_size: tuple[int, int] = (0, 0)
        self.last: int | None = None

    def wants(self, index: int) -> bool:
        return self.last is None or index - self.last >= self.interval

    def add(self, index: int, x: torch.Tensor, invd: torch.Tensor) -> None:
        """x: (3, H, W) frame in [0, 1], invd: (h, w) its inverse depth."""
        H, W = x.shape[-2:]
        self.source_size = (H, W)
        scale = min(self.settings.size / max(H, W), 1.0)
        if scale < 1.0:
            size = (max(round(H * scale), 2), max(round(W * scale), 2))
            x = F.interpolate(x[None].float(), size=size, mode="bilinear", antialias=True, align_corners=False)[0]
        self.colors.append((x.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu())
        self.depths.append(invd.half().cpu())
        self.last = index
        if len(self.colors) >= max(self.settings.max_frames, 2) * 2:
            self.colors, self.depths = self.colors[::2], self.depths[::2]
            self.interval *= 2


def load_lama(device: torch.device) -> Any:
    """LaMa from the torch hub directory, downloaded on first use. Takes (image, mask), both (1, C, H, W)."""
    checkpoint_dir = path.join(torch.hub.get_dir(), "checkpoints")
    model_path = path.join(checkpoint_dir, LAMA_FILE)
    if not path.exists(model_path):
        os.makedirs(checkpoint_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=checkpoint_dir) as tmp_dir:
            tmp_path = path.join(tmp_dir, LAMA_FILE)
            torch.hub.download_url_to_file(LAMA_URL, tmp_path, progress=True)
            sha256 = hashlib.sha256()
            with open(tmp_path, "rb") as f:
                while chunk := f.read(1 << 20):
                    sha256.update(chunk)
            if sha256.hexdigest() != LAMA_SHA256:
                raise RuntimeError(f"{LAMA_URL}: unexpected checkpoint hash {sha256.hexdigest()}")
            shutil.move(tmp_path, model_path)
    return torch.jit.load(model_path, map_location=device).eval()


def lama_fill(model: Any, image: torch.Tensor, mask: torch.Tensor, size: int) -> torch.Tensor:
    """image: (3, H, W) in [0, 1], mask: (1, H, W), 1 where to fill. Returns the image with the mask filled.

    The model fills an image of at most `size` pixels on its long side. What it leaves off in color against the
    surroundings of the mask is taken out again (the difference on the known side, continued smoothly into the mask).
    """
    H, W = image.shape[-2:]
    image = image.float()
    m = (mask > 0.5).float()
    scale = min(size / max(H, W), 1.0)
    x, xm = image[None], m[None]
    if scale < 1.0:
        small = (max(round(H * scale), LAMA_MULTIPLE), max(round(W * scale), LAMA_MULTIPLE))
        x = F.interpolate(x, size=small, mode="bilinear", antialias=True, align_corners=False)
        xm = (F.interpolate(xm, size=small, mode="bilinear", antialias=True, align_corners=False) > 0.01).float()
    h, w = x.shape[-2:]
    pad = (0, (-w) % LAMA_MULTIPLE, 0, (-h) % LAMA_MULTIPLE)
    xp = F.pad(x, pad, mode="replicate")
    mp = F.pad(xm, pad, mode="replicate")
    out = model(xp * (1 - mp), mp)[:, :, :h, :w].float().clamp(0, 1)
    out = out + push_pull_fill((x - out)[0], xm[0])[None] * xm
    if scale < 1.0:
        out = F.interpolate(out, size=(H, W), mode="bicubic", align_corners=False)
    return torch.lerp(image, out[0].clamp(0, 1), m)


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """mask: (h, w) float."""
    if radius <= 0:
        return mask
    return F.max_pool2d(mask[None, None], 2 * radius + 1, stride=1, padding=radius)[0, 0]


@dataclass
class SeenBackground:
    """The farthest surface the samples of a shot show at every pixel. Kept small in CPU memory: one per shot is
    held until the plates are built."""

    color: torch.Tensor  # (3, Hp, Wp) uint8
    invd: torch.Tensor  # (h, w) float16
    observed: torch.Tensor  # (h, w) bool, where enough samples show the surface
    stable: torch.Tensor  # (h, w) bool, where it also keeps its color
    source_size: tuple[int, int]


def _seen_background(samples: PlateSamples, device: torch.device, settings: PlateSettings) -> SeenBackground | None:
    N = len(samples.colors)
    min_count = max(settings.min_count, math.ceil(settings.min_fraction * N), 1)
    if N < min_count:
        return None
    invd = torch.stack(samples.depths).to(device).float()  # (N, h, w)
    h, w = invd.shape[-2:]
    far = invd.kthvalue(min(max(settings.far_rank, 1), N), dim=0).values
    near = (invd > far * (1 + settings.depth_tolerance)).float()
    m = max(settings.edge_margin, 0)
    if m > 0:
        near = F.max_pool2d(near[:, None], 2 * m + 1, stride=1, padding=m)[:, 0]
    use = near < 0.5  # (N, h, w): the sample shows the background here
    observed = use.sum(dim=0) >= min_count
    nan = torch.full_like(invd, float("nan"))
    plate_invd = torch.where(use, invd, nan).nanmedian(dim=0).values
    plate_invd = torch.where(plate_invd.isnan(), far, plate_invd)
    del invd, near, nan

    Hp, Wp = samples.colors[0].shape[-2:]
    color = torch.zeros((3, Hp, Wp), device=device)
    stable = torch.zeros((Hp, Wp), device=device)
    cols = (torch.arange(Wp, device=device) * w) // Wp
    rows_per_chunk = max((48 * 1536) // Wp, 8)
    for r0 in range(0, Hp, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, Hp)
        rows = (torch.arange(r0, r1, device=device) * h) // Hp
        u = use[:, rows][:, :, cols].unsqueeze(1)  # (N, 1, rows, Wp)
        c = torch.stack([s[:, r0:r1] for s in samples.colors]).to(device).float() / 255  # (N, 3, rows, Wp)
        count = u.sum(0).clamp(min=1)
        mean = (c * u).sum(0) / count
        spread = ((c - mean).abs() * u).sum(0) / count
        med = torch.where(u, c, torch.full_like(c, float("nan"))).nanmedian(dim=0).values
        color[:, r0:r1] = torch.where(med.isnan(), mean, med)
        stable[r0:r1] = (spread.amax(dim=0) <= settings.max_spread).float()
        del u, c, mean, spread, med
    stable_d = (F.interpolate(stable[None, None], size=(h, w), mode="area")[0, 0] > 0.9) & observed
    # Unknown pixels get a neutral continuation, so that resampling near them does not pick up garbage
    unknown = 1 - F.interpolate(observed.float()[None, None], size=(Hp, Wp), mode="nearest")[0]
    color = push_pull_fill(color, unknown)
    return SeenBackground(
        color=(color.clamp(0, 1) * 255).round().to(torch.uint8).cpu(),
        invd=plate_invd.half().cpu(),
        observed=observed.cpu(),
        stable=stable_d.cpu(),
        source_size=samples.source_size,
    )


def seen_background(samples: PlateSamples, device: torch.device, settings: PlateSettings) -> SeenBackground | None:
    """None: too few samples."""
    with torch.inference_mode():
        try:
            return _seen_background(samples, device, settings)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
        return _seen_background(samples, torch.device("cpu"), settings)


def cleared_layer(
    seen: PlateLayer,
    known: torch.Tensor,
    level: float,
    model: Any,
    settings: PlateSettings,
) -> PlateLayer | None:
    """The seen layer without what stays in front of the background for the whole shot.

    known: (h, w) bool, where the seen layer is known. Background that changes is kept as it is
    level: inverse depth, in the units of the layer's depth, beyond which the layer is background
    """
    h, w = seen.invd.shape
    remove = (~known | (seen.invd > level)).float()
    if float(remove.mean()) > 0.9 or float(remove.max()) == 0:
        return None
    # The background the shot shows stays, right up to what is removed: the fill goes on from it
    size = seen.color.shape[-2:]
    remove_p = F.interpolate(remove[None, None], size=size, mode="bilinear", align_corners=False)[0] > 0.01
    color = lama_fill(model, seen.color, remove_p.float(), settings.fill_size)
    invd = push_pull_fill(seen.invd[None], remove[None])[0]
    reach = max(round(settings.fill_reach * w), 1)
    core = 1 - _dilate(1 - remove, reach)  # farther than `reach` from real background
    return PlateLayer(color=color, invd=invd, valid=1 - core)


@dataclass(frozen=True)
class AlignSettings:
    # Long side of the images the optical flow is computed at
    flow_size: int = 768
    # Forward-backward flow difference (pixels at flow_size) up to which the flow is trusted
    max_flow_error: float = 1.5
    # Size (plate pixels) of the cells over which the lighting of the image is matched to the video's
    light_cell: int = 32
    max_gain: float = 3.0
    # Mean color difference (0-1) to the background the video shows above which the image does not fit
    max_error: float = 0.06


def _load_raft(device: torch.device) -> torch.nn.Module:
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    return raft_large(weights=Raft_Large_Weights.DEFAULT).to(device).eval()


def _fit_aspect(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """image (3, H, W) center-cropped to the aspect ratio of size (h, w) and resized to it."""
    H, W = image.shape[-2:]
    h, w = size
    if H * w > W * h:
        ch = round(W * h / w)
        image = image[:, (H - ch) // 2 : (H - ch) // 2 + ch]
    elif H * w < W * h:
        cw = round(H * w / h)
        image = image[:, :, (W - cw) // 2 : (W - cw) // 2 + cw]
    return F.interpolate(image[None].float(), size=size, mode="bicubic", antialias=True, align_corners=False)[0]


def _cell_gain(
    target: torch.Tensor, source: torch.Tensor, known: torch.Tensor, cell: int, limit: float
) -> torch.Tensor:
    """Factor (3, h, w) from source to target (both (3, h, w)) over cells where known (1, h, w), continued smoothly."""
    h, w = target.shape[-2:]
    wd = F.avg_pool2d(known[None], cell, ceil_mode=True)[0]
    td = F.avg_pool2d((target * known)[None], cell, ceil_mode=True)[0]
    sd = F.avg_pool2d((source * known)[None], cell, ceil_mode=True)[0]
    ok = wd > 0.5
    gain = torch.where(ok, (td + 0.01 * wd) / (sd + 0.01 * wd).clamp(min=1e-6), 1.0).clamp(1 / limit, limit)
    gain = push_pull_fill(gain, (~ok).float())
    return F.interpolate(gain[None], size=(h, w), mode="bilinear", align_corners=False)[0]


@torch.inference_mode()
def align_background(
    image: torch.Tensor,
    reference: torch.Tensor,
    background: torch.Tensor,
    device: torch.device,
    settings: AlignSettings | None = None,
) -> tuple[torch.Tensor, float]:
    """A picture of the scene without the people in it (3, H, W) in [0, 1], aligned to the video's view and lighting
    by what the video shows of the background.

    reference: (3, Hp, Wp) in [0, 1], what the video shows; background: (h, w) bool, where that is background
    Returns the picture (3, Hp, Wp) and the median color difference (0-1) to the reference on the background: large
    when the picture is not of this view."""
    settings = settings or AlignSettings()
    reference = reference.to(device).float()
    Hp, Wp = reference.shape[-2:]
    picture = _fit_aspect(image.to(device), (Hp, Wp)).clamp(0, 1)
    known = F.interpolate(background.to(device).float()[None, None], size=(Hp, Wp), mode="nearest")[0]
    if float(known.mean()) < 0.02:
        return picture, float("inf")
    # Same brightness for the flow
    gain = _cell_gain(reference, picture, known, max(Hp, Wp) // 4, settings.max_gain)
    scale = settings.flow_size / max(Hp, Wp)
    fh, fw = (max(round(v * scale / 8) * 8, 128) for v in (Hp, Wp))

    def small(x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x[None], size=(fh, fw), mode="area").clamp(0, 1) * 2 - 1

    raft = _load_raft(device)
    a, b = small(reference), small(picture * gain)
    flow = raft(a, b)[-1]  # video -> picture
    back = raft(b, a)[-1]
    del raft
    gy, gx = torch.meshgrid(torch.arange(fh, device=device), torch.arange(fw, device=device), indexing="ij")

    def grid(f: torch.Tensor) -> torch.Tensor:
        return torch.stack([(gx + f[0, 0]) / (fw - 1) * 2 - 1, (gy + f[0, 1]) / (fh - 1) * 2 - 1], dim=-1)[None]

    error = (flow + F.grid_sample(back, grid(flow), align_corners=True, padding_mode="border")).norm(dim=1)
    known_s = F.interpolate(known[None], size=(fh, fw), mode="area")[0] > 0.99
    trusted = known_s & (error < settings.max_flow_error)
    if float(trusted.float().mean()) < 0.01:
        return picture, float("inf")
    # Behind the people, the flow goes on smoothly from the background around them
    flow = push_pull_fill(flow[0], (~trusted).float())[None]
    flow = F.interpolate(flow, size=(Hp, Wp), mode="bilinear", align_corners=False)
    flow = flow * torch.tensor([Wp / fw, Hp / fh], device=device).view(1, 2, 1, 1)
    gy, gx = torch.meshgrid(torch.arange(Hp, device=device), torch.arange(Wp, device=device), indexing="ij")
    g = torch.stack([(gx + flow[0, 0]) / (Wp - 1) * 2 - 1, (gy + flow[0, 1]) / (Hp - 1) * 2 - 1], dim=-1)[None]
    warped = F.grid_sample(picture[None], g, mode="bicubic", align_corners=True, padding_mode="border")[0]
    # The video's lighting, cell by cell, continued into what the video does not show
    warped = (warped * _cell_gain(reference, warped, known, settings.light_cell, settings.max_gain)).clamp(0, 1)
    # Median: what the video shows in front of the background in places (people at the edge of the background mask)
    # does not count
    diff = (warped - reference).abs().mean(dim=0)[known[0] > 0.5]
    return warped, float(diff.median())


def picture_layer(
    seen: PlateLayer,
    known: torch.Tensor,
    level: float,
    picture: torch.Tensor,
    device: torch.device,
    max_error: float,
) -> PlateLayer | None:
    """Like cleared_layer, with what the video does not show taken from a picture of the scene without the people
    (3, H, W). None: the picture is not of the video's view."""
    background = known & (seen.invd <= level)
    aligned, error = align_background(picture, seen.color, background, device)
    if not error <= max_error:
        print(f"iw3.vr180: the background picture does not fit the video (difference {error:.3f})", file=sys.stderr)
        return None
    remove = (~known | (seen.invd > level)).float()
    size = seen.color.shape[-2:]
    remove_p = (F.interpolate(remove[None, None], size=size, mode="bilinear", align_corners=False)[0] > 0.01).float()
    # What is left off in color against the background around it is taken out, as for the fill of the image model
    aligned = aligned + push_pull_fill(seen.color.float() - aligned, remove_p) * remove_p
    color = torch.lerp(seen.color.float(), aligned.clamp(0, 1), remove_p)
    invd = push_pull_fill(seen.invd[None], remove[None])[0]
    return PlateLayer(color=color, invd=invd, valid=torch.ones_like(invd))


def build_plate(
    seen: SeenBackground,
    subject: float,
    device: torch.device,
    settings: PlateSettings,
    lama: Any = None,
    picture: torch.Tensor | None = None,
) -> BackgroundPlate | None:
    """subject: focal-normalized inverse depth of the shot's subject. lama: see load_lama (None: seen layer only).
    picture: (3, H, W) the scene without the people, for what the video never shows (else LaMa fills it).
    None: the shot shows no background behind the subject."""
    observed, stable = seen.observed.to(device), seen.stable.to(device)
    invd = seen.invd.to(device).float()
    behind = observed & (invd < subject / 1.5)
    if float(behind.float().mean()) < 0.02:
        return None
    first = PlateLayer(color=seen.color.to(device).float() / 255, invd=invd, valid=stable.float())
    layers = [first]
    # Halfway (in log depth) between the subject and the background behind it
    level = math.sqrt(subject * float(invd[behind].median()))
    cleared = None
    if picture is not None:
        cleared = picture_layer(first, observed, level, picture, device, settings.max_picture_error)
    if cleared is None and lama is not None:
        cleared = cleared_layer(first, observed, level, lama, settings)
    if cleared is not None:
        layers.append(cleared)
    # Stored at the frame size, so that the plate is rendered with the frame's geometry
    for layer in layers:
        if tuple(layer.color.shape[-2:]) != seen.source_size:
            color = F.interpolate(layer.color[None], size=seen.source_size, mode="bicubic", align_corners=False)
            layer.color = color[0].clamp(0, 1)
        layer.color = layer.color.half()
    return BackgroundPlate(layers=layers)


# ---------------------------------------------------------------------------------------------------------------------
# rendering


def apply_fields(x: torch.Tensor, fields: torch.Tensor) -> torch.Tensor:
    """Warp maps (C, h, w) of the source view into an eye with warp fields (1, 2L, h, w) (see MLBWWarper.fields)."""
    h, w = fields.shape[-2:]
    num_layers = fields.shape[1] // 2
    ys = torch.linspace(-1, 1, h, device=x.device)
    xs = torch.linspace(-1, 1, w, device=x.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    out = torch.zeros((x.shape[0], h, w), device=x.device)
    for i in range(num_layers):
        grid = torch.stack([gx + fields[0, i], gy], dim=-1)[None]
        warped = F.grid_sample(x[None].float(), grid, mode="bilinear", padding_mode="border", align_corners=True)[0]
        out += warped * fields[0, num_layers + i]
    return out


def background_side(value: torch.Tensor, hole: torch.Tensor, sign: float, reach: int = 3) -> torch.Tensor:
    """For hole pixels, the smallest value among the first `reach` pixels beyond the hole on its background side
    (left of the hole in the left eye, sign < 0; right of it in the right eye). inf where there is none.

    value: (h, w), hole: (h, w) bool."""
    if sign > 0:
        return background_side(value.flip(-1), hole.flip(-1), -sign, reach).flip(-1)
    h, w = value.shape
    inf = float("inf")
    v = torch.where(hole, torch.full_like(value, inf), value)
    v = -F.max_pool2d(F.pad(-v[None, None], (reach - 1, 0, 0, 0), value=-inf), (1, reach), stride=1)[0, 0]
    idx = torch.arange(w, device=value.device).expand(h, w)
    src = torch.where(hole, torch.full_like(idx, -1), idx).cummax(dim=1).values
    out = v.gather(1, src.clamp(min=0))
    return torch.where(src < 0, torch.full_like(out, inf), out)


def side_error(
    frame: torch.Tensor, plate: torch.Tensor, hole: torch.Tensor, sign: float, reach: int, skip: int
) -> torch.Tensor:
    """For hole pixels, the difference (0-1) between the frame and the plate beyond the hole on its background side,
    where both show the same. inf where there is no background side.

    frame, plate: (3, h, w) in eye-image space, hole: (h, w) bool. `reach` pixels are compared, the first `skip`
    beyond the hole left out: these have the remains of the foreground's edge."""
    if sign > 0:
        return side_error(frame.flip(-1), plate.flip(-1), hole.flip(-1), -sign, reach, skip).flip(-1)
    h, w = hole.shape
    idx = torch.arange(w, device=hole.device).expand(h, w)
    edge = torch.where(hole, torch.full_like(idx, -1), idx).cummax(dim=1).values  # last pixel before the hole
    ok = (~hole).float()[None]
    pad = (reach - 1, 0, 0, 0)  # the window ends at the pixel
    num = F.avg_pool2d(F.pad((frame - plate).abs() * ok, pad)[None], (1, reach), stride=1)[0]
    den = F.avg_pool2d(F.pad(ok, pad)[None], (1, reach), stride=1)[0]
    at = (edge - skip).clamp(0, w - 1)
    error = (num / den.clamp(min=1e-6)).amax(dim=0).gather(1, at)
    known = (edge - skip >= 0) & (den[0].gather(1, at) > 0)
    return torch.where(known, error, torch.full_like(error, float("inf")))


def side_shading(
    frame: torch.Tensor,
    plate: torch.Tensor,
    hole: torch.Tensor,
    sign: float,
    reach: int,
    skip: int,
    fade: int,
    margin: int = 0,
) -> torch.Tensor:
    """Factor (3, h, w) that carries the frame's shading beside a hole (a shadow the plate does not have) into the
    plate: frame / plate on the hole's background side (like side_error), over the `margin` pixels beside the hole
    that the plate also covers and fading to 1 within `fade` pixels into the hole. 1 elsewhere."""
    if sign > 0:
        flipped = side_shading(frame.flip(-1), plate.flip(-1), hole.flip(-1), -sign, reach, skip, fade, margin)
        return flipped.flip(-1)
    h, w = hole.shape
    idx = torch.arange(w, device=hole.device).expand(h, w)
    # The first hole pixel at or right of each pixel: a pixel beside a hole takes that hole's edge
    big = torch.full_like(idx, w)
    start = torch.where(hole, idx, big).flip(-1).cummin(dim=1).values.flip(-1)
    edge = torch.where(hole, torch.full_like(idx, -1), idx).cummax(dim=1).values
    beside = ~hole & (start < w) & (start - idx <= margin)
    edge = torch.where(beside, start - 1, edge)
    ok = (~hole).float()[None]
    pad = (reach - 1, 0, 0, 0)
    num = F.avg_pool2d(F.pad(frame.float() * ok, pad)[None], (1, reach), stride=1)[0]
    den = F.avg_pool2d(F.pad(plate.float() * ok, pad)[None], (1, reach), stride=1)[0]
    at = (edge - skip).clamp(0, w - 1)[None].expand(3, h, w)
    ratio = ((num.gather(2, at) + 0.01) / (den.gather(2, at) + 0.01)).clamp(1 / SHADE_LIMIT, SHADE_LIMIT)
    reach_in = (1 - (idx - edge).float() / max(fade, 1)).clamp(0, 1)
    weight = ((hole | beside) & (edge - skip >= 0)).float() * torch.where(beside, torch.ones_like(reach_in), reach_in)
    # Even out row to row
    rows = 2
    wsum = F.avg_pool2d(weight[None, None], (2 * rows + 1, 1), stride=1, padding=(rows, 0))[0]
    rsum = F.avg_pool2d(((ratio - 1) * weight)[None], (2 * rows + 1, 1), stride=1, padding=(rows, 0))[0]
    return 1 + rsum / wsum.clamp(min=1e-6) * weight


def lighting_gain(
    frame: torch.Tensor, plate: torch.Tensor, weight: torch.Tensor, limit: float, scale: int = 4
) -> torch.Tensor:
    """Factor (3, h, w) from the brightness of the plate to that of the frame (both (3, h, w)), where both show the
    same surface (weight (1, h, w)), continued smoothly into the rest: next to a hole, the plate goes on in the hole
    as bright as the frame is beside it. Within [1 / limit, limit]."""
    h, w = frame.shape[-2:]
    wd = F.avg_pool2d(weight[None].float(), scale, ceil_mode=True)[0]
    fd = F.avg_pool2d((frame.float() * weight)[None], scale, ceil_mode=True)[0]
    pd = F.avg_pool2d((plate.float() * weight)[None], scale, ceil_mode=True)[0]
    known = wd > 0.5
    if not bool(known.any()):
        return torch.ones_like(frame, dtype=torch.float32)
    # A little of both in the dark, where the ratio means nothing
    gain = torch.where(known, (fd + 0.005 * wd) / (pd + 0.005 * wd).clamp(min=1e-6), 1.0).clamp(1 / limit, limit)
    gain = push_pull_fill(gain, (~known).float())
    gain = F.interpolate(gain[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    return gain.clamp(1 / limit, limit)


def _to_window(x: torch.Tensor, geom: RenderGeometry) -> torch.Tensor:
    """x: (C, h, w) in eye-image space. Returns it (C, he, we) in the window (see render_mask)."""
    sg = get_sample_grid(geom, x.device)
    out = F.grid_sample(x[None], sg.grid, mode="bilinear", padding_mode="border", align_corners=True)
    return F.avg_pool2d(out, geom.supersample)[0]


def _eye_mask(mask: torch.Tensor, geom: RenderGeometry, sign: float, holes: HoleSettings) -> torch.Tensor:
    """Inpainting mask (1, he, we) in the eye window for a hole mask (h, w) in eye-image space."""
    m = render_mask(mask.float(), geom)[None]
    if sign < 0:
        m = m.flip(-1)
    m = prepare_mask(m, holes)
    if sign < 0:
        m = m.flip(-1)
    return m[0]


def _toward(mask: torch.Tensor, background: int, foreground: int, sign: float) -> torch.Tensor:
    """mask: (..., h, w) float of one eye, grown along the rows by `background` pixels toward the background side of
    a hole (left of it in the left eye, sign < 0) and by `foreground` pixels toward its foreground side."""
    left, right = (background, foreground) if sign < 0 else (foreground, background)
    x = mask.reshape(1, -1, *mask.shape[-2:])
    x = F.max_pool2d(F.pad(x, (right, left, 0, 0)), (1, left + right + 1), stride=1)
    return x.reshape(mask.shape)


@dataclass
class LayerView:
    """A plate layer as one eye shows it."""

    delta: torch.Tensor  # (h, w) per-eye shift of the layer in source pixels
    shown: torch.Tensor  # (h, w) the shift of the surface each eye-image pixel shows
    valid: torch.Tensor  # (h, w) bool, where the eye may use the layer
    color: torch.Tensor  # (3, h, w) the eye image at the size of the depth map
    eye: torch.Tensor  # (3, he, we) the eye's window


def layer_view(
    layer: PlateLayer, delta: torch.Tensor, fields: torch.Tensor, sign: float, geom: RenderGeometry, holes: HoleSettings
) -> LayerView:
    """delta: (h, w) per-eye shift of the layer in source pixels, fields: its warp fields for this eye."""
    h, w = delta.shape
    warped = apply_fields(torch.stack([delta, layer.valid]), fields)
    # The layer has disocclusions of its own
    valid = (warped[1] > 0.99) & (hole_mask(delta * (w / geom.src_w), sign, holes) < 0.5)
    eye, _ = render_eye(layer.color.float(), fields, geom)
    return LayerView(
        delta=delta,
        shown=warped[0],
        valid=valid,
        color=apply_fields(layer.small((h, w)), fields),
        eye=eye,
    )


def strip_labels(mask: torch.Tensor, max_iterations: int = 4096) -> torch.Tensor:
    """Connected regions of mask (h, w) bool: a label (h, w) long per region, -1 outside."""
    h, w = mask.shape
    m = mask.float()[None, None]
    labels = (torch.arange(1, h * w + 1, device=mask.device, dtype=torch.float32).view(1, 1, h, w)) * m
    for i in range(max_iterations):
        grown = F.max_pool2d(labels, 3, stride=1, padding=1) * m
        if i % 16 == 15 and torch.equal(grown, labels):
            break
        labels = grown
    out = labels[0, 0].long() - 1
    return torch.where(mask, out, torch.full_like(out, -1))


def strip_decision(
    hole: torch.Tensor,
    domain: torch.Tensor,
    fits: torch.Tensor,
    previous: torch.Tensor | None,
    settings: PlateSettings,
) -> torch.Tensor:
    """Weight (h, w) 0-1 of a plate layer on each strip (connected region) of hole, on its domain.

    A strip takes the layer where most of its domain fits; a strip that had it in the last frame (previous: the last
    weight, carried along with the subject's motion) keeps it unless most of it stops fitting. A change of decision
    fades in over a few frames. A strip that is new is decided at once."""
    labels = strip_labels(hole)
    n = int(labels.max()) + 1
    if n <= 0:
        return torch.zeros_like(hole, dtype=torch.float32)
    inside = labels >= 0
    idx = labels.clamp(min=0)

    def per_strip(values: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(n, device=hole.device)
        return out.index_add_(0, idx[inside], values[inside].float())

    count = per_strip(domain)
    share = per_strip(fits) / count.clamp(min=1)
    if previous is not None:
        carried = _dilate(previous, USED_REACH)
        known = per_strip((carried > 0).float() * domain)
        before = per_strip(carried * domain) / known.clamp(min=1)
        is_new = known < 0.5 * count
    else:
        before = torch.zeros(n, device=hole.device)
        is_new = torch.ones(n, dtype=torch.bool, device=hole.device)
    keep = before >= 0.5
    threshold = torch.where(keep, settings.strip_keep, settings.strip_start)
    target = (share >= threshold).float() * (count > 0)
    step = settings.strip_fade
    state = torch.where(is_new, target, before + (target - before).clamp(-step, step))
    return torch.where(inside & domain, state[idx], torch.zeros_like(idx, dtype=torch.float32))


class PlateFill:
    """Fills the disocclusions of one eye from the plate, frame after frame of a shot."""

    def __init__(self, sign: float, holes: HoleSettings, settings: PlateSettings):
        self.sign = sign
        self.holes = holes
        self.settings = settings
        # Per layer, its weight (h, w) and brightness match (3, h, w) in the last frame
        self.used: list[torch.Tensor] = []
        self.gains: list[torch.Tensor] = []

    def reset(self) -> None:
        self.used = []
        self.gains = []

    def __call__(
        self,
        eye: torch.Tensor,
        color: torch.Tensor,
        hole: torch.Tensor,
        hole_eye: torch.Tensor,
        delta: torch.Tensor,
        fields: torch.Tensor,
        layers: list[LayerView],
        geom: RenderGeometry,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """eye: (3, he, we) rendered eye, color: (3, H, W) the frame
        hole: (h, w) disocclusion mask in eye-image space (see hole_mask), hole_eye: (1, he, we) the same in the window
        delta: (h, w) per-eye shift of the frame in source pixels, fields: its warp fields for this eye
        layers: the plate's layers for this eye, in order of preference
        Returns the eye and the hole coverage (1, he, we) that is left for the inpainting model.
        """
        sign, holes, settings = self.sign, self.holes, self.settings
        h, w = hole.shape
        hole_b = hole > 0.5
        if not bool(hole_b.any()):
            return eye, hole_eye
        used, self.used = self.used, []
        gains, self.gains = self.gains, []
        # Shift and color of the surface each eye-image pixel shows
        shown = apply_fields(delta[None], fields)[0]
        shown_color = apply_fields(F.adaptive_avg_pool2d(color.float()[None], (h, w))[0], fields)
        side = background_side(shown, hole_b, sign)
        around = _dilate(hole_b.float(), 2) > 0.5
        remaining = hole_b
        filled = torch.zeros_like(hole_eye)
        eye = eye.float()
        for i, layer in enumerate(layers):
            # The layer fills a hole where it shows the surface of the hole's background side ...
            tolerance = settings.match_tolerance * side + settings.match_offset
            behind = remaining & layer.valid & side.isfinite() & (layer.shown <= side + tolerance)
            match = behind & (layer.shown >= side - tolerance)
            if not bool(match.any()):
                self.used.append(torch.zeros_like(side))
                self.gains.append(gains[i] if i < len(gains) else torch.empty(0, device=side.device))
                continue
            # ... and, in the lighting of the frame, fits the frame there
            tolerance = settings.match_tolerance * shown + settings.match_offset
            same = layer.valid & ~around & ((layer.shown - shown).abs() <= tolerance)
            gain = lighting_gain(shown_color, layer.color, same[None].float(), settings.max_gain)
            # The brightness match changes slowly: measured beside the hole every frame, it follows every move of the
            # subject's shadow and of the hole's edge, and the plate would flicker with it
            if i < len(gains) and gains[i].shape == gain.shape:
                gain = torch.lerp(gains[i], gain, settings.gain_rate)
            self.gains.append(gain)
            error = side_error(shown_color, layer.color * gain, hole_b, sign, ERROR_REACH, ERROR_SKIP)
            fits = error <= settings.max_error
            # One decision per strip of hole, kept from frame to frame: a patchwork of the plate and the frame (whose
            # background changes, e.g. under a moving shadow) would come and go with every frame
            previous = used[i] if i < len(used) and used[i].shape == side.shape else None
            # Where it clearly does not fit, never, whatever the rest of the strip does
            wrong = error > settings.max_error * settings.strip_wrong
            weight = strip_decision(hole_b, match & ~wrong, match & fits, previous, settings)
            self.used.append(weight)
            if not bool((weight > 0).any()):
                continue
            use = weight > 0.5
            remaining = remaining & ~use
            # The frame's own shading at the hole's edge (the subject's moving shadow) continues into the plate, so
            # that the plate meets the frame there whichever way the edge moves
            shade = side_shading(
                shown_color, layer.color * gain, hole_b, sign, ERROR_REACH, ERROR_SKIP, SHADE_FADE, PLATE_MARGIN
            )
            gain_eye = _to_window(gain * shade, geom)
            layer_eye = (layer.eye * gain_eye).clamp(0, 1)
            filled = torch.maximum(filled, _eye_mask(use, geom, sign, holes))
            # The layer shows in the hole and on its background side, and stops at the hole's foreground side: the
            # foreground keeps its own outline. The rows of the depth map step sideways along a slanted outline:
            # smoothed down the rows, the steps become a slope
            cover = _toward(weight, PLATE_MARGIN, 0, sign)
            cover = F.avg_pool2d(cover[None, None], (5, 1), stride=1, padding=(2, 0), count_include_pad=False)[0]
            cover = F.avg_pool2d(render_mask(cover[0], geom)[None], 3, stride=1, padding=1, count_include_pad=False)[0]
            eye = torch.lerp(eye, layer_eye, cover)
        return eye, hole_eye * (1 - filled)
