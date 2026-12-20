"""Static surround for VR180 output (prototype).

For shots from a static camera, the area around the video window is filled with a panorama that is built once per
shot and rendered in stereo:

- plate: median of the shot's sampled frames, after aligning them to the first one
- panorama: the plate placed at the display FOV in a 180x180 equirectangular image, then outpainted with Flux Fill in
  perspective views around it (diffusion models expect perspective images)
- depth: Depth Pro 2 on the same views, scaled to the plate's depth, as inverse distance along the viewing ray
- stereo: each eye rendered once by forward splatting with a z-buffer

Each frame is then blended over the surround, which follows small camera drift and exposure changes of the video.

Coordinates: +x right, +y down, +z forward. lon/lat are radians; lat > 0 is below the horizon.
"""

import gc
import hashlib
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from os import path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from .depth import DepthEstimator
from .stereo import ShotMapping

HALF_PI = math.pi / 2


@dataclass(frozen=True)
class SurroundSettings:
    prompt: str = "a realistic photo of the same place, natural continuation of the scene, consistent lighting"
    # diffusers repository (or local folder) providing the Flux Fill text encoders, VAE and scheduler
    base_model: str = "fuliucansheng/FLUX.1-Fill-dev-diffusers"
    # Flux Fill transformer: a local .gguf/.safetensors file or "<user>/<repo>/<file>" on Hugging Face
    transformer: str = "YarvixPA/FLUX.1-Fill-dev-GGUF/flux1-fill-dev-Q4_K_S.gguf"
    steps: int = 28
    guidance: float = 30.0
    # "group": stream the transformer's blocks from CPU memory (fits small GPUs), "none": keep it on the GPU
    offload: str = "group"
    # Outpainting compute precision: auto (bfloat16 where supported natively, else float16), float16, bfloat16, float32
    precision: str = "auto"
    seed: int = 0
    view_size: int = 1024
    view_fov: float = 90.0
    # (yaw, pitch) of the outpainting views in degrees, in order. pitch > 0 looks down
    views: tuple[tuple[float, float], ...] = (
        (45.0, 0.0),
        (-45.0, 0.0),
        (0.0, -45.0),
        (0.0, 45.0),
        (45.0, -45.0),
        (-45.0, -45.0),
        (45.0, 45.0),
        (-45.0, 45.0),
    )
    # Panorama resolution per 180 degrees
    panorama_size: int = 2048
    # Known pixels next to a hole that are regenerated, so the new content continues smoothly (view pixels)
    mask_grow: int = 24
    # Width of the video/surround blend, as a fraction of the source width
    blend: float = 0.05
    # Put the original frame back into the panorama under the video window, so the blend band shows the same content
    # as the video even when the outpainting model changed it slightly
    paste_plate: bool = True
    # The surround fades out beyond this latitude, and near the +-90 degree longitude edges (degrees)
    lat_limit: float = 80.0
    fade: float = 8.0
    plate_frames: int = 16
    plate_size: int = 1024
    # Hide the subject from the outpainting model, which otherwise tends to copy people into the surroundings.
    # The subject area is under the video window, so it is never seen
    remove_subject: bool = True
    # Margin around the subject mask (plate width scale)
    subject_margin: float = 0.03
    track_drift: bool = True
    color_match: bool = True
    # Exponential smoothing of the drift / exposure estimates (0 = none)
    track_smooth: float = 0.8
    supersample: int = 2
    cache_dir: str | None = None


# ---------------------------------------------------------------------------------------------------------------------
# geometry


def rotation(yaw: float, pitch: float, device: torch.device) -> torch.Tensor:
    """View-to-world rotation. yaw > 0 turns right, pitch > 0 looks down (degrees)."""
    y, p = math.radians(yaw), math.radians(pitch)
    ry = torch.tensor([[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]])
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, math.cos(p), math.sin(p)], [0.0, -math.sin(p), math.cos(p)]])
    return (ry @ rx).to(device)


def equirect_lonlat(size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixel-center lon, lat of a 180x180 equirectangular image. Each (size, size)."""
    t = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) / size * math.pi - HALF_PI
    lat, lon = torch.meshgrid(t, t, indexing="ij")
    return lon, lat


def equirect_dirs(size: int, device: torch.device) -> torch.Tensor:
    lon, lat = equirect_lonlat(size, device)
    return torch.stack([lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()])


def dirs_to_grid(d: torch.Tensor) -> torch.Tensor:
    """Directions (3, h, w) -> grid_sample grid (1, h, w, 2) on a 180x180 equirect. Rear directions fall outside."""
    lon = torch.atan2(d[0], d[2])
    lat = torch.atan2(d[1], torch.hypot(d[0], d[2]))
    return torch.stack([lon / HALF_PI, lat / HALF_PI], dim=-1).unsqueeze(0)


def pinhole_rays(width: int, height: int, focal: float, device: torch.device) -> torch.Tensor:
    """Unnormalized view rays (x/f, y/f, 1) of pixel centers. (3, height, width)"""
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5 - width / 2) / focal
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5 - height / 2) / focal
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([x, y, torch.ones_like(x)])


def panorama_to_view(pano: torch.Tensor, rot: torch.Tensor, width: int, height: int, focal: float) -> torch.Tensor:
    """Sample a pinhole view (C, height, width) from a 180x180 equirect (C, S, S)."""
    d = torch.einsum("ij,jhw->ihw", rot, pinhole_rays(width, height, focal, pano.device))
    grid = dirs_to_grid(d).to(pano.dtype)
    return F.grid_sample(pano[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def view_to_panorama(
    view: torch.Tensor, rot: torch.Tensor, focal: float, size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a pinhole view (C, h, w) onto a 180x180 equirect. Returns (C, S, S) and the covered area (1, S, S)."""
    h, w = view.shape[-2:]
    r = torch.einsum("ji,jhw->ihw", rot, equirect_dirs(size, view.device))  # world -> view
    front = r[2] > 1e-6
    z = r[2].clamp(min=1e-6)
    gx = (focal * r[0] / z + w / 2) / w * 2 - 1
    gy = (focal * r[1] / z + h / 2) / h * 2 - 1
    valid = front & (gx.abs() <= 1) & (gy.abs() <= 1)
    grid = torch.stack([torch.where(front, gx, 2.0), torch.where(front, gy, 2.0)], dim=-1).unsqueeze(0)
    out = F.grid_sample(view[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    return out, valid[None].float()


def erp360_canvas(
    plate: torch.Tensor,
    display_fov: float,
    width: int,
    background: tuple[float, float, float] = (0.0, 1.0, 0.0),
    pitch: float = 0.0,
) -> torch.Tensor:
    """360x180 equirect canvas (3, width // 2, width) with the plate (3, h, w) shown at `display_fov` (horizontal)
    straight ahead, `pitch` degrees below eye level, and `background` elsewhere. Input for panorama outpainting
    models."""
    device = plate.device
    H = width // 2
    h, w = plate.shape[-2:]
    focal = (w / 2) / math.tan(math.radians(display_fov) / 2)
    # Prefilter to about the canvas scale (canvas pixels per radian = width / 2pi; plate: focal near the center)
    scale = (width / (2 * math.pi)) / focal
    if scale < 1:
        size = (max(round(h * scale), 2), max(round(w * scale), 2))
        plate = F.interpolate(plate[None].float(), size=size, mode="bilinear", antialias=True, align_corners=False)[0]
        focal *= size[1] / w
        h, w = size
    lon = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width * 2 * math.pi - math.pi
    lat = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H * math.pi - HALF_PI
    lat, lon = torch.meshgrid(lat, lon, indexing="ij")
    d = torch.stack([lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()])
    x, y, z = torch.einsum("ji,jhw->ihw", rotation(0.0, pitch, device), d)  # world -> view
    front = z > 1e-6
    zc = z.clamp(min=1e-6)
    gx = (focal * x / zc + w / 2) / w * 2 - 1
    gy = (focal * y / zc + h / 2) / h * 2 - 1
    valid = front & (gx.abs() <= 1) & (gy.abs() <= 1)
    grid = torch.stack([torch.where(front, gx, 2.0), torch.where(front, gy, 2.0)], dim=-1)[None]
    sample = F.grid_sample(plate[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    bg = torch.tensor(background, device=device, dtype=torch.float32).view(3, 1, 1)
    return torch.where(valid[None], sample, bg).clamp(0, 1)


def panorama_front(img: torch.Tensor, size: int, lift: float = 0.0) -> torch.Tensor:
    """Front hemisphere (3, size, size) of a 360x180 (2:1) or 180x180 (1:1) equirect panorama (3, H, W), turned up by
    `lift` degrees (what was that far below the horizon is straight ahead)."""
    h, w = img.shape[-2:]
    if abs(w - 2 * h) <= max(2, w // 100):
        span = math.pi
    elif abs(w - h) <= max(2, w // 100):
        span = HALF_PI
    else:
        raise ValueError(f"panorama must be 2:1 (360x180) or 1:1 (180x180) equirectangular, got {w}x{h}")
    lon, lat = equirect_lonlat(size, img.device)
    if lift:
        d = torch.einsum("ij,jhw->ihw", rotation(0.0, lift, img.device), equirect_dirs(size, img.device))
        lon = torch.atan2(d[0], d[2])
        lat = torch.atan2(d[1], torch.hypot(d[0], d[2]))
    grid = torch.stack([lon / span, lat / HALF_PI], dim=-1)[None]
    return F.grid_sample(img[None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


def erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    return -F.max_pool2d(-mask[None], 2 * radius + 1, stride=1, padding=radius)[0]


def dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    return F.max_pool2d(mask[None], 2 * radius + 1, stride=1, padding=radius)[0]


def box_blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x
    k = 2 * radius + 1
    return F.avg_pool2d(x[None], k, stride=1, padding=radius, count_include_pad=False)[0]


def inner_feather(known: torch.Tensor, radius: int) -> torch.Tensor:
    """0 outside the known area and at its boundary, rising to 1 within `radius` pixels inside."""
    return box_blur(erode(known, radius), radius // 2).clamp(0, 1)


def extend_view(view: torch.Tensor, margin: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A pinhole view (C, h, w) continued smoothly by `margin` pixels on every side, and its weight (1, h', w'): 1 on
    the view and the inner half of the continuation, falling to 0 at its outer edge."""
    if margin <= 0:
        return view, torch.ones_like(view[:1])
    C, h, w = view.shape
    out = F.pad(view[None].float(), (margin, margin, margin, margin))[0]
    hole = torch.ones_like(out[:1])
    hole[:, margin : margin + h, margin : margin + w] = 0
    out = push_pull_fill(out, hole)
    ys = torch.arange(h + 2 * margin, device=view.device, dtype=torch.float32)
    xs = torch.arange(w + 2 * margin, device=view.device, dtype=torch.float32)
    dy = (margin - ys).clamp(min=0) + (ys - (margin + h - 1)).clamp(min=0)
    dx = (margin - xs).clamp(min=0) + (xs - (margin + w - 1)).clamp(min=0)
    dist = torch.maximum(dy[:, None], dx[None, :])
    # Solid for the first half of the margin
    return out, smoothstep(2 * (1 - dist / margin))[None]


# ---------------------------------------------------------------------------------------------------------------------
# plate and drift tracking


def phase_correlation(a: torch.Tensor, b_fft_conj: torch.Tensor) -> tuple[float, float]:
    """Subpixel shift s with a(x) = b(x - s), from windowed image a and conj(FFT(windowed b))."""
    r = torch.fft.fft2(a) * b_fft_conj
    c = torch.fft.ifft2(r / (r.abs() + 1e-8)).real
    h, w = c.shape
    i = int(c.argmax())
    py, px = divmod(i, w)

    def refine(v_m: float, v_0: float, v_p: float) -> float:
        den = v_m - 2 * v_0 + v_p
        return 0.0 if abs(den) < 1e-12 else 0.5 * (v_m - v_p) / den

    dx = px + refine(float(c[py, (px - 1) % w]), float(c[py, px]), float(c[py, (px + 1) % w]))
    dy = py + refine(float(c[(py - 1) % h, px]), float(c[py, px]), float(c[(py + 1) % h, px]))
    if dx > w / 2:
        dx -= w
    if dy > h / 2:
        dy -= h
    return dx, dy


class TrackingReference:
    """Plate border area used to estimate the drift and exposure of each frame relative to the plate."""

    def __init__(self, plate: torch.Tensor, size: int = 512, center: float = 0.5):
        h, w = plate.shape[-2:]
        scale = size / max(h, w)
        self.size = (max(round(h * scale), 8), max(round(w * scale), 8))
        small = F.interpolate(plate[None].float(), size=self.size, mode="area")[0]
        hs, ws = self.size
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, hs, device=plate.device),
            torch.linspace(-1, 1, ws, device=plate.device),
            indexing="ij",
        )
        # The subject is usually in the middle; the border area is mostly static background
        # Soft edges: a hard mask edge is a fixed structure that pulls the correlation peak to zero shift
        self.ring = smoothstep((torch.maximum(xx.abs(), yy.abs()) - center) / 0.25)
        hann = torch.hann_window(hs, device=plate.device)[:, None] * torch.hann_window(ws, device=plate.device)[None]
        self.window = hann * self.ring
        gray = small.mean(0)
        self.ref_conj = torch.fft.fft2((gray - gray.mean()) * self.window).conj()
        self.ref_mean = (small * self.ring).sum((1, 2)) / self.ring.sum()

    def measure(self, frame: torch.Tensor) -> tuple[float, float, torch.Tensor]:
        """frame: (3, H, W). Returns the shift (dx, dy) in frame pixels and the per-channel exposure gain."""
        h, w = frame.shape[-2:]
        small = F.interpolate(frame[None].float(), size=self.size, mode="area")[0]
        gray = small.mean(0)
        dx, dy = phase_correlation((gray - gray.mean()) * self.window, self.ref_conj)
        mean = (small * self.ring).sum((1, 2)) / self.ring.sum()
        gain = (mean / self.ref_mean.clamp(min=1e-3)).clamp(0.8, 1.25)
        return dx * w / self.size[1], dy * h / self.size[0], gain


def translate(img: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    """Shift (C, H, W) content by (dx, dy) pixels, bilinear. Uncovered areas are zero."""
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return img
    h, w = img.shape[-2:]
    theta = torch.tensor([[1.0, 0.0, -2 * dx / w], [0.0, 1.0, -2 * dy / h]], device=img.device)[None]
    grid = F.affine_grid(theta, [1, img.shape[0], h, w], align_corners=False).to(img.dtype)
    return F.grid_sample(img[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]


def push_pull_fill(img: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """Fill hole (1, h, w) pixels of img (C, h, w) with a smooth continuation of the surroundings."""
    levels = []
    x, w = img * (1 - hole), 1 - hole
    while True:
        levels.append((x, w))
        if min(x.shape[-2:]) <= 2 or bool(w.min() > 0):
            break
        x = F.avg_pool2d(x[None], 2, ceil_mode=True)[0]
        w = F.avg_pool2d(w[None], 2, ceil_mode=True)[0]
    filled = levels[-1][0] / levels[-1][1].clamp(min=1e-6)
    for x, w in reversed(levels[:-1]):
        up = F.interpolate(filled[None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0]
        known = x / w.clamp(min=1e-6)
        filled = torch.lerp(up, known, w.clamp(0, 1))
    return torch.lerp(img, filled, hole)


def salient_mask(plate: torch.Tensor, estimator: DepthEstimator, settings: SurroundSettings) -> torch.Tensor | None:
    """Soft mask (1, h, w) of the salient subject of the plate (3, h, w), with a margin. None: no subject."""
    invd = estimator.infer_image(plate)
    saliency = estimator.subject_model.saliency(plate, invd)
    mask = (saliency > estimator.analysis.saliency_threshold).float()
    if float(mask.mean()) < estimator.analysis.min_salient_fraction:
        return None
    mask = F.interpolate(mask[None, None], size=plate.shape[-2:], mode="bilinear", align_corners=False)[0]
    mask = dilate((mask > 0.5).float(), max(round(settings.subject_margin * plate.shape[-1]), 1))
    return box_blur(mask, 4).clamp(0, 1)


def remove_subject(plate: torch.Tensor, estimator: DepthEstimator, settings: SurroundSettings) -> torch.Tensor:
    """Replace the salient subject of the plate (3, h, w) with a blurred continuation of its surroundings."""
    mask = salient_mask(plate, estimator, settings)
    return plate if mask is None else push_pull_fill(plate, mask)


def aligned_median(frames: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Median of frames (3, h, w) after aligning each to the first one. Returns (3, h, w) float on device."""
    first = frames[0].to(device).float() / 255
    if len(frames) == 1:
        return first
    ref = TrackingReference(first)
    stack = [first]
    for f in frames[1:]:
        x = f.to(device).float() / 255
        dx, dy, _ = ref.measure(x)
        stack.append(translate(x, -dx, -dy))
    return torch.stack(stack).median(dim=0).values


# ---------------------------------------------------------------------------------------------------------------------
# outpainting


def resolve_hub_file(spec: str) -> str:
    if path.isfile(spec):
        return spec
    from huggingface_hub import hf_hub_download

    parts = spec.split("/")
    if len(parts) < 3:
        raise ValueError(f"{spec}: expected a local file or <user>/<repo>/<file>")
    return hf_hub_download("/".join(parts[:2]), "/".join(parts[2:]))


def inference_dtype(device: torch.device, precision: str = "auto") -> torch.dtype:
    if precision != "auto":
        return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[precision]
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(device) >= (8, 0) else torch.float16
    return torch.float32


def _finite_float16(module: torch.nn.Module, args: Any, output: Any) -> Any:
    """Forward hook: Flux activations can exceed the float16 range; keep block outputs finite."""

    def fix(x: Any) -> Any:
        if torch.is_tensor(x) and x.dtype == torch.float16:
            return torch.nan_to_num(x, nan=0.0, posinf=65504.0, neginf=-65504.0)
        return x

    return tuple(fix(o) for o in output) if isinstance(output, tuple) else fix(output)


class FluxFillOutpainter:
    """Flux Fill via diffusers. The prompt is encoded once on the CPU, so the text encoders never use GPU memory."""

    def __init__(self, settings: SurroundSettings, device: torch.device):
        from diffusers import AutoencoderKL, FluxFillPipeline, FluxTransformer2DModel, GGUFQuantizationConfig

        self.settings = settings
        self.device = device
        dtype = inference_dtype(device, settings.precision)
        text_pipe = FluxFillPipeline.from_pretrained(
            settings.base_model, transformer=None, vae=None, torch_dtype=torch.bfloat16
        )
        with torch.inference_mode():
            prompt_embeds, pooled, _ = text_pipe.encode_prompt(
                settings.prompt, None, device=torch.device("cpu"), max_sequence_length=512
            )
        del text_pipe
        gc.collect()

        file = resolve_hub_file(settings.transformer)
        kwargs: dict[str, Any] = {"config": settings.base_model, "subfolder": "transformer", "torch_dtype": dtype}
        if file.endswith(".gguf"):
            kwargs["quantization_config"] = GGUFQuantizationConfig(compute_dtype=dtype)
        transformer = FluxTransformer2DModel.from_single_file(file, **kwargs)
        if dtype == torch.float16:
            for block in list(transformer.transformer_blocks) + list(transformer.single_transformer_blocks):
                block.register_forward_hook(_finite_float16)
        self.pipe = FluxFillPipeline.from_pretrained(
            settings.base_model,
            transformer=transformer,
            text_encoder=None,
            text_encoder_2=None,
            tokenizer=None,
            tokenizer_2=None,
            torch_dtype=dtype,
        )
        if settings.offload == "group" and device.type == "cuda":
            self.pipe.transformer.enable_group_offload(
                onload_device=device, offload_type="block_level", num_blocks_per_group=1, use_stream=True
            )
            self.pipe.vae.to(device)
        elif settings.offload == "none":
            self.pipe.to(device)
        else:
            raise ValueError(f"unknown offload mode: {settings.offload}")
        # The Flux VAE decoder overflows in float16; decode in float32 (tiled, to bound memory)
        self.decoder = None
        if dtype == torch.float16:
            self.decoder = AutoencoderKL.from_pretrained(
                settings.base_model, subfolder="vae", torch_dtype=torch.float32
            ).to(device)
            self.decoder.enable_tiling()
        self.pipe.set_progress_bar_config(disable=True)
        self.prompt_embeds = prompt_embeds.to(device, dtype)
        self.pooled = pooled.to(device, dtype)

    @torch.inference_mode()
    def __call__(self, image: torch.Tensor, mask: torch.Tensor, seed: int) -> torch.Tensor:
        """image: (3, n, n) in [0, 1], mask: (1, n, n), 1 = generate. Returns (3, n, n) on the input device."""
        n = image.shape[-1]
        out = self.pipe(
            prompt_embeds=self.prompt_embeds,
            pooled_prompt_embeds=self.pooled,
            image=TF.to_pil_image(image.float().clamp(0, 1).cpu()),
            mask_image=TF.to_pil_image(mask.float().cpu()),
            height=n,
            width=n,
            guidance_scale=self.settings.guidance,
            num_inference_steps=self.settings.steps,
            generator=torch.Generator("cpu").manual_seed(seed),
            output_type="pt" if self.decoder is None else "latent",
        ).images
        if self.decoder is None:
            return out[0].float().to(image.device)
        latents = self.pipe._unpack_latents(out, n, n, self.pipe.vae_scale_factor).float()
        config = self.decoder.config
        decoded = self.decoder.decode(latents / config.scaling_factor + config.shift_factor, return_dict=False)[0]
        return (decoded[0] / 2 + 0.5).clamp(0, 1).to(image.device)


OutpaintFn = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


def outpaint_panorama(
    plate: torch.Tensor, display_fov: float, settings: SurroundSettings, outpaint: OutpaintFn, pitch: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """plate: (3, h, w) shown at `display_fov` (horizontal), `pitch` degrees below eye level. Returns panorama
    (3, S, S) and coverage (1, S, S)."""
    S = settings.panorama_size
    device = plate.device
    plate_focal = (plate.shape[-1] / 2) / math.tan(math.radians(display_fov) / 2)
    pano, known = view_to_panorama(plate.float(), rotation(0.0, pitch, device), plate_focal, S)
    known = (known > 0.5).float()
    n = settings.view_size
    focal = (n / 2) / math.tan(math.radians(settings.view_fov) / 2)
    # mask_grow in panorama pixels (view pixels per radian near the view center = focal)
    feather = max(round(settings.mask_grow * S / (math.pi * focal)), 1)
    for i, (yaw, pitch) in enumerate(settings.views):
        rot = rotation(yaw, pitch, device)
        view = panorama_to_view(pano, rot, n, n, focal)
        view_known = panorama_to_view(known, rot, n, n, focal)
        hole = (view_known < 0.999).float()
        if hole.mean() < 0.002:
            continue
        hole = dilate(hole, settings.mask_grow)
        generated = outpaint(view, hole, settings.seed + i)
        back, valid = view_to_panorama(generated, rot, focal, S)
        weight = valid * (1 - inner_feather(known, feather))
        pano = torch.lerp(pano, back, weight)
        known = torch.maximum(known, valid)
    return pano.clamp(0, 1), known


# ---------------------------------------------------------------------------------------------------------------------
# depth


def ray_cosine(width: int, height: int, focal: float, device: torch.device) -> torch.Tensor:
    """cos(angle to the optical axis) of pixel centers (height, width); converts z-depth to ray distance."""
    return pinhole_rays(width, height, focal, device).norm(dim=0).reciprocal()


@torch.inference_mode()
def view_inverse_distance(estimator: DepthEstimator, image: torch.Tensor, focal_norm: float) -> torch.Tensor:
    """Inverse ray distance (1/m) of a pinhole image (3, H, W) with focal length / width `focal_norm`,
    at the resolution of the depth model output."""
    invd = estimator.infer_image(image)
    h, w = invd.shape
    p_z = invd / focal_norm
    return p_z * ray_cosine(w, h, focal_norm * w, invd.device)


def panorama_inverse_distance(
    pano: torch.Tensor,
    known: torch.Tensor,
    plate: torch.Tensor,
    plate_focal_norm: float,
    display_fov: float,
    estimator: DepthEstimator,
    settings: SurroundSettings,
    pitch: float = 0.0,
    margin: float = 0.0,
) -> torch.Tensor:
    """Inverse ray distance (1/m) of the panorama (1, S, S), in the scale of the plate's metric depth.
    margin: the plate's depth is continued this far (fraction of its width) beyond its border (see paste_plate)."""
    S = pano.shape[-1]
    device = pano.device
    display_focal_norm = 0.5 / math.tan(math.radians(display_fov) / 2)
    p_plate = view_inverse_distance(estimator, plate, plate_focal_norm)
    h, w = p_plate.shape
    p_view, _ = extend_view(p_plate[None], round(margin * w))
    p, have = view_to_panorama(p_view, rotation(0.0, pitch, device), display_focal_norm * w, S)
    have = (have > 0.5).float()
    n = settings.view_size
    focal = (n / 2) / math.tan(math.radians(settings.view_fov) / 2)
    focal_norm = focal / n
    feather = max(S // 128, 1)
    for yaw, pitch in settings.views:
        rot = rotation(yaw, pitch, device)
        view = panorama_to_view(pano, rot, n, n, focal)
        pv = view_inverse_distance(estimator, view, focal_norm)
        back, valid = view_to_panorama(pv[None], rot, focal_norm * pv.shape[-1], S)
        overlap = (have > 0.5) & (valid > 0.5) & (back > 1e-6) & (p > 1e-6)
        if int(overlap.sum()) > 256:
            back = back * (p[overlap] / back[overlap]).median()
        weight = valid * (1 - inner_feather(have, feather))
        p = torch.lerp(p, back, weight)
        have = torch.maximum(have, valid)
    # Areas no view covered are faded out; treat them as far away
    return torch.where(known > 0.5, p, torch.zeros_like(p)).clamp(min=0)


# ---------------------------------------------------------------------------------------------------------------------
# stereo rendering


def _splat_rows(
    src: torch.Tensor, row0: int, row1: int, N: int, sign: float, ipd: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project source rows [row0, row1) of an N x N equirect grid into the eye.

    src: (5, S, S) = rgb, alpha, q. Returns target flat index, inverse distance from the eye, and rgba (4, n).
    """
    device = src.device
    t = (torch.arange(N, device=device, dtype=torch.float32) + 0.5) / N * math.pi - HALF_PI
    lat, lon = torch.meshgrid(t[row0:row1], t, indexing="ij")
    grid = torch.stack([lon / HALF_PI, lat / HALF_PI], dim=-1)[None]
    values = F.grid_sample(src[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    q = values[4].clamp(min=0)
    # Point = d / q; seen from the eye at e: (d / q - e), with the same direction as (d - e * q)
    vx = lat.cos() * lon.sin() - sign * ipd * 0.5 * q
    vy = lat.sin()
    vz = lat.cos() * lon.cos()
    inv_dist = q / torch.sqrt(vx * vx + vy * vy + vz * vz)
    tx = torch.floor((torch.atan2(vx, vz) + HALF_PI) / math.pi * N).long()
    ty = torch.floor((torch.atan2(vy, torch.hypot(vx, vz)) + HALF_PI) / math.pi * N).long()
    ok = (tx >= 0) & (tx < N) & (ty >= 0) & (ty < N)
    return (ty * N + tx)[ok], inv_dist[ok], values[:4][:, ok]


@torch.inference_mode()
def render_surround_eye(
    pano: torch.Tensor,
    alpha: torch.Tensor,
    q: torch.Tensor,
    sign: float,
    ipd: float,
    eye_size: int,
    supersample: int,
    fill_iterations: int = 16,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Render one eye of the surround by forward splatting with a z-buffer.

    pano: (3, S, S), alpha: (1, S, S) coverage, q: (1, S, S) apparent inverse ray distance (0 = infinity).
    sign: -1 for the left eye, +1 for the right eye. Returns premultiplied RGB (3, E, E).
    """
    device = pano.device
    N = eye_size * supersample
    src = torch.cat([pano, alpha, q]).float()
    zbuf = torch.full((N * N,), -1.0, device=device)
    for r0 in range(0, N, chunk_rows):
        index, depth, _ = _splat_rows(src, r0, min(r0 + chunk_rows, N), N, sign, ipd)
        zbuf.scatter_reduce_(0, index, depth, reduce="amax")
    acc = torch.zeros((4, N * N), device=device)
    count = torch.zeros((N * N,), device=device)
    for r0 in range(0, N, chunk_rows):
        index, depth, rgba = _splat_rows(src, r0, min(r0 + chunk_rows, N), N, sign, ipd)
        win = depth >= zbuf[index] - 1e-7
        acc.index_add_(1, index[win], rgba[:, win])
        count.index_add_(0, index[win], torch.ones_like(depth[win]))
    covered = (count > 0).float().view(1, N, N)
    out = (acc / count.clamp(min=1)).view(4, N, N)
    del acc, count
    zmap = zbuf.view(1, N, N).clamp(min=0)

    # Fill disocclusions from the background side: prefer farther (smaller inverse distance) neighbors
    for _ in range(fill_iterations):
        if bool(covered.min() > 0):
            break
        w = covered / (zmap + 0.05) ** 2
        num = F.avg_pool2d((out * w)[None], 3, stride=1, padding=1)[0]
        den = F.avg_pool2d(w[None], 3, stride=1, padding=1)[0]
        znum = F.avg_pool2d((zmap * w)[None], 3, stride=1, padding=1)[0]
        hole = (covered == 0) & (den > 0)
        out = torch.where(hole, num / den.clamp(min=1e-12), out)
        zmap = torch.where(hole, znum / den.clamp(min=1e-12), zmap)
        covered = torch.where(hole, torch.ones_like(covered), covered)
    out = F.avg_pool2d(out[None], supersample)[0]
    rgb, a = out[:3], out[3:4].clamp(0, 1)
    return rgb * a


def edge_fade(eye_size: int, settings: SurroundSettings, device: torch.device) -> torch.Tensor:
    lon, lat = equirect_lonlat(eye_size, device)
    fade = math.radians(max(settings.fade, 1e-3))
    lat_limit = math.radians(settings.lat_limit)
    f = smoothstep((lat_limit - lat.abs()) / fade) * smoothstep((HALF_PI - lon.abs()) / fade)
    return f[None]


# ---------------------------------------------------------------------------------------------------------------------
# per shot


@dataclass
class Surround:
    left: torch.Tensor  # (3, E, E) premultiplied, half
    right: torch.Tensor
    tracking: TrackingReference | None
    # Source pixels -> surround equirect pixels, for drift compensation
    pixels_per_source_pixel: float
    shift: tuple[float, float] = (0.0, 0.0)
    gain: torch.Tensor | None = None

    def reset(self) -> None:
        self.shift = (0.0, 0.0)
        self.gain = None

    def update(
        self, frame: torch.Tensor, settings: SurroundSettings
    ) -> tuple[tuple[float, float], torch.Tensor | None]:
        """Track the frame (3, H, W). Returns the surround shift (equirect pixels) and exposure gain."""
        if self.tracking is None:
            return (0.0, 0.0), None
        dx, dy, gain = self.tracking.measure(frame)
        sx, sy = dx * self.pixels_per_source_pixel, dy * self.pixels_per_source_pixel
        if not settings.track_drift:
            sx = sy = 0.0
        if not settings.color_match:
            gain = torch.ones_like(gain)
        a = settings.track_smooth if self.gain is not None else 0.0
        self.shift = (a * self.shift[0] + (1 - a) * sx, a * self.shift[1] + (1 - a) * sy)
        self.gain = gain if self.gain is None else torch.lerp(gain, self.gain, a)
        return self.shift, self.gain

    def eyes(self, shift: tuple[float, float], gain: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        left, right = self.left.float(), self.right.float()
        left, right = translate(left, *shift), translate(right, *shift)
        if gain is not None:
            left, right = left * gain.view(3, 1, 1), right * gain.view(3, 1, 1)
        return left, right


def cache_key(parts: list[Any]) -> str:
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:16]


def load_cached(prefix: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    color_path, known_path = prefix + "_panorama.png", prefix + "_coverage.png"
    if not (path.isfile(color_path) and path.isfile(known_path)):
        return None
    with Image.open(color_path) as c, Image.open(known_path) as k:
        return TF.to_tensor(c.convert("RGB")), TF.to_tensor(k.convert("L"))


def save_cached(prefix: str, pano: torch.Tensor, known: torch.Tensor) -> None:
    os.makedirs(path.dirname(prefix), exist_ok=True)
    TF.to_pil_image(pano.float().clamp(0, 1).cpu()).save(prefix + "_panorama.png")
    TF.to_pil_image(known.float().clamp(0, 1).cpu()).save(prefix + "_coverage.png")


@dataclass
class ShotInput:
    frames: list[torch.Tensor]  # (3, h, w) uint8, CPU
    source_focal: float  # focal length / width of the source frames
    mapping: ShotMapping


def paste_plate(
    pano: torch.Tensor, plate: torch.Tensor, display_fov: float, pitch: float = 0.0, margin: float = 0.0
) -> torch.Tensor:
    """Blend the plate (3, h, w) into a 180x180 panorama (3, S, S) at `display_fov`, feathered inside its border.

    margin: the plate is continued this far (fraction of its width) beyond its border, fading out. The eyes see near
    content at the border shifted sideways (the surround is rendered in stereo): there, the continuation shows instead
    of what the panorama has beyond the border, which the outpainting model drew a little differently."""
    S = pano.shape[-1]
    focal = (plate.shape[-1] / 2) / math.tan(math.radians(display_fov) / 2)
    m = round(margin * plate.shape[-1])
    if m <= 0:
        back, valid = view_to_panorama(plate.float(), rotation(0.0, pitch, pano.device), focal, S)
        return torch.lerp(pano, back, inner_feather((valid > 0.5).float(), max(S // 256, 2)))
    view, weight = extend_view(plate.float(), m)
    back, valid = view_to_panorama(torch.cat([view, weight]), rotation(0.0, pitch, pano.device), focal, S)
    return torch.lerp(pano, back[:3], back[3:].clamp(0, 1) * valid)


def border_parallax(
    plate: torch.Tensor, shot: ShotInput, estimator: DepthEstimator, ipd: float, display_fov: float
) -> float:
    """How far (fraction of the plate's width) an eye sees the content at the plate's border shifted sideways, with a
    little to spare."""
    p = view_inverse_distance(estimator, plate, shot.source_focal)
    q = shot.mapping(p)
    ring = torch.ones_like(q, dtype=torch.bool)
    b = max(min(q.shape) // 16, 1)
    ring[b:-b, b:-b] = False
    angle = float(torch.quantile(q[ring].float(), 0.95)) * ipd * 0.5  # radians
    focal = 0.5 / math.tan(math.radians(display_fov) / 2)  # display focal length / width
    return min(2 * (angle * focal + 0.01), 0.3)


def build_surrounds(
    shots: dict[int, ShotInput],
    display_fov: float,
    source_width: int,
    estimator: DepthEstimator,
    settings: SurroundSettings,
    ipd: float,
    eye_size: int,
    cache_name: str,
    make_outpainter: Callable[[], OutpaintFn] | None = None,
    external: torch.Tensor | None = None,
    pitch: float = 0.0,
    lift: float = 0.0,
) -> dict[int, Surround]:
    """Build the surround of each shot. `cache_name` identifies the input in cache file names.

    external: a finished 360x180 or 180x180 equirect panorama (3, H, W) with the frame straight ahead at
    `display_fov`, `pitch` + `lift` degrees below eye level, e.g. from a panorama outpainting model. It is turned up
    by `lift`. When given, it is used for every shot and nothing is outpainted here.
    """
    device = estimator.device
    plates = {shot: aligned_median(s.frames[: max(settings.plate_frames, 1)], device) for shot, s in shots.items()}

    panoramas: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    todo = []
    margins: dict[int, float] = {}
    for shot, plate in plates.items():
        if external is not None:
            pano = panorama_front(external.to(device), settings.panorama_size, lift).clamp(0, 1)
            if settings.paste_plate:
                margins[shot] = border_parallax(plate, shots[shot], estimator, ipd, display_fov)
                pano = paste_plate(pano, plate, display_fov, pitch, margins[shot])
            panoramas[shot] = (pano, torch.ones_like(pano[:1]))
            continue
        key = cache_key(
            [
                cache_name,
                shot,
                tuple(plate.shape),
                round(display_fov, 3),
                *([round(pitch, 3)] if pitch else []),
                settings.prompt,
                settings.base_model,
                settings.transformer,
                settings.steps,
                settings.guidance,
                settings.seed,
                settings.views,
                settings.view_size,
                settings.view_fov,
                settings.panorama_size,
                settings.mask_grow,
                settings.remove_subject,
                settings.subject_margin,
            ]
        )
        prefix = path.join(settings.cache_dir, f"{cache_name}_shot{shot:03d}_{key}") if settings.cache_dir else ""
        cached = load_cached(prefix) if prefix else None
        if cached is not None:
            panoramas[shot] = (cached[0].to(device), cached[1].to(device))
        else:
            todo.append((shot, prefix))

    if todo:
        clean = {
            shot: remove_subject(plates[shot], estimator, settings) if settings.remove_subject else plates[shot]
            for shot, _ in todo
        }
        # Flux needs the GPU to itself
        estimator.to(torch.device("cpu"))
        torch.cuda.empty_cache()
        outpaint = make_outpainter() if make_outpainter is not None else FluxFillOutpainter(settings, device)
        for shot, prefix in todo:
            pano, known = outpaint_panorama(clean[shot], display_fov, settings, outpaint, pitch)
            panoramas[shot] = (pano, known)
            if prefix:
                save_cached(prefix, pano, known)
        del outpaint
        gc.collect()
        torch.cuda.empty_cache()
        estimator.to(device)

    fade = edge_fade(eye_size, settings, device)
    display_focal_px = (source_width / 2) / math.tan(math.radians(display_fov) / 2)
    surrounds = {}
    for shot, (pano, known) in panoramas.items():
        s = shots[shot]
        p = panorama_inverse_distance(
            pano, known, plates[shot], s.source_focal, display_fov, estimator, settings, pitch, margins.get(shot, 0.0)
        )
        q = s.mapping(p)
        alpha = inner_feather(known, max(settings.panorama_size // 256, 1))
        eyes = [
            (render_surround_eye(pano, alpha, q, sign, ipd, eye_size, settings.supersample) * fade).half()
            for sign in (-1.0, 1.0)
        ]
        tracking = TrackingReference(plates[shot]) if (settings.track_drift or settings.color_match) else None
        surrounds[shot] = Surround(
            left=eyes[0],
            right=eyes[1],
            tracking=tracking,
            # A source pixel near the center subtends 1 / f_display radians; the equirect has E / pi pixels per radian
            pixels_per_source_pixel=eye_size / (math.pi * display_focal_px),
        )
    return surrounds
