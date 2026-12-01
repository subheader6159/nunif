"""M2SVid (google-research/m2svid, Apache License 2.0) as a VR180 inpainting model.

M2SVid is Stable Video Diffusion conditioned on a left view, the right view warped from it and the disocclusion
mask; it generates the right view in a single network evaluation. Here the left view is the source frame rendered
into the eye's window without disparity, and the warped view is the rendered eye.

The model was trained at 512x512, so eye crops are processed in overlapping 512x512 tiles, only where there are holes.
Generated pixels are used only inside the (closed and dilated) hole mask.
"""

import math
import os
from os import path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from nunif.modules.gaussian_filter import SeparableGaussianFilter2d

from .models.m2svid.autoencoder import Encoder, VideoDecoder
from .models.m2svid.openaimodel import Timestep
from .models.m2svid.video_model import VideoUNet

M2SVID_URLS = {
    True: "https://storage.googleapis.com/gresearch/m2svid/m2svid_weights.pt",
    False: "https://storage.googleapis.com/gresearch/m2svid/m2svid_no_full_atten_weights.pt",
}

UNET_CONFIG: dict[str, Any] = dict(
    adm_in_channels=768,
    num_classes="sequential",
    use_checkpoint=False,
    in_channels=13,
    out_channels=4,
    model_channels=320,
    attention_resolutions=[4, 2, 1],
    num_res_blocks=2,
    channel_mult=[1, 2, 4, 4],
    num_head_channels=64,
    use_linear_in_transformer=True,
    transformer_depth=1,
    context_dim=1024,
    spatial_transformer_attn_type="softmax",
    extra_ff_mix_layer=True,
    use_spatial_context=True,
    merge_strategy="learned_with_images",
    video_kernel_size=[3, 1, 1],
)
VAE_CONFIG: dict[str, Any] = dict(
    double_z=True,
    z_channels=4,
    resolution=256,
    in_channels=3,
    out_ch=3,
    ch=128,
    ch_mult=[1, 2, 4, 4],
    num_res_blocks=2,
    attn_resolutions=[],
    dropout=0.0,
)
SCALE_FACTOR = 0.18215
SIGMA = 700.0
COND_AUG = 0.02
MOTION_BUCKET_ID = 127.0
# Conditioning frame rate. Training used 5-30 fps; output frame rates are higher, so the closest value is used
FPS_ID = 30.0
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
# Mask preprocessing of M2SVid's inference script
MASK_CLOSING = 11
MASK_DILATION = 3
TILE_SIZE = 512
TILE_OVERLAP = 128
# Frames per VAE encoder call, to limit GPU memory
ENCODE_CHUNK = 2
# Context frames on each side when the decoder has to decode a video in shorter groups
DECODE_CONTEXT = 2
# Box filter size (applied twice) for the color correction of generated pixels
RESIDUAL_SIZE = 31
# Gaussian blend width at the hole border (pixels)
BLEND_SIZE = 31


class ResidualAttentionBlock(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential()
        self.mlp.add_module("c_fc", nn.Linear(width, width * 4))
        self.mlp.add_module("gelu", nn.GELU())
        self.mlp.add_module("c_proj", nn.Linear(width * 4, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int):
        super().__init__()
        self.resblocks = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.resblocks:
            x = block(x)
        return x


class OpenCLIPVisionH14(nn.Module):
    """Image tower of OpenCLIP ViT-H-14 (parameter names as in open_clip's VisionTransformer)."""

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, width: int = 1280, layers: int = 32, heads: int = 16, patch: int = 14, image_size: int = 224):
        super().__init__()
        self.image_size = image_size
        grid = image_size // patch
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch, stride=patch, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros(grid * grid + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.zeros(width, 1024))
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, 3, H, W) in [-1, 1]. Returns (N, 1024)."""
        size = (self.image_size, self.image_size)
        x = F.interpolate(x.float(), size=size, mode="bicubic", align_corners=True, antialias=True)
        x = ((x + 1.0) * 0.5 - self.mean) / self.std
        x = self.conv1(x.to(self.conv1.weight.dtype))
        x = x.flatten(2).transpose(1, 2)
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.transformer(self.ln_pre(x).transpose(0, 1))  # LND
        x = self.ln_post(x[0])
        return x @ self.proj


class CondEncoder(nn.Module):
    """Mode of the SD VAE posterior (sgm AutoencoderKLModeOnly.encode)."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder(attn_type="vanilla", **VAE_CONFIG)
        self.quant_conv = nn.Conv2d(8, 8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_conv(self.encoder(x))[:, :4]


class M2SVidModel(nn.Module):
    # Checkpoint prefix -> module name
    PREFIXES = {
        "model.diffusion_model.": "unet.",
        "conditioner.embedders.0.open_clip.model.visual.": "clip.",
        "conditioner.embedders.3.encoder.encoder.": "encoder_left.encoder.",
        "conditioner.embedders.3.encoder.quant_conv.": "encoder_left.quant_conv.",
        "conditioner.embedders.5.encoder.encoder.": "encoder_warped.encoder.",
        "conditioner.embedders.5.encoder.quant_conv.": "encoder_warped.quant_conv.",
        "first_stage_model.decoder.": "decoder.",
    }

    def __init__(self, full_attention: bool = True):
        super().__init__()
        self.unet = VideoUNet(
            **UNET_CONFIG,
            attn_inpainting_strategy="spatial_full_attention" if full_attention else None,
        )
        self.clip = OpenCLIPVisionH14()
        self.encoder_left = CondEncoder()
        self.encoder_warped = CondEncoder()
        self.decoder = VideoDecoder(attn_type="vanilla", video_kernel_size=[3, 1, 1], **VAE_CONFIG)
        self.timestep = Timestep(256)
        # Frames per decoder call. None = all frames
        self.decode_frames: int | None = None

    def load_checkpoint(self, checkpoint_path: str) -> None:
        data = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        state_dict = {}
        for key, value in data["module"].items():
            key = key.removeprefix("module.")
            for prefix, name in self.PREFIXES.items():
                if key.startswith(prefix):
                    state_dict[name + key[len(prefix) :]] = value
                    break
        self.load_state_dict(state_dict, strict=True)

    @property
    def dtype(self) -> torch.dtype:
        return self.clip.conv1.weight.dtype

    @torch.inference_mode()
    def forward(self, left: torch.Tensor, warped: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """One video (T frames). left: (T, 3, H, W) in [0, 1], H and W multiples of 64; warped: (T, 3, H, W) in
        [0, 1] with the holes set to 0; mask: (T, 1, H, W) disocclusion mask (0 or 1).
        Returns the generated right view (T, 3, H, W) in [0, 1]."""
        T, _, H, W = left.shape
        device, dtype = left.device, self.dtype
        generator = torch.Generator(device=device).manual_seed(0)

        def cond_noise(x: torch.Tensor) -> torch.Tensor:
            return x + COND_AUG * torch.randn(x.shape, generator=generator, device=device, dtype=x.dtype)

        with torch.autocast(device.type, dtype=torch.float16, enabled=dtype == torch.float16):
            left = left.float() * 2 - 1
            warped = warped.float() * 2 - 1
            context = self.clip(left)[:, None].to(dtype)
            z_left = _per_frames(self.encoder_left, cond_noise(left).to(dtype))
            z_warped = _per_frames(self.encoder_warped, cond_noise(warped).to(dtype))
            latent_mask = F.interpolate(
                mask.float() * 2 - 1, size=(H // 8, W // 8), mode="bilinear", align_corners=False
            )
            values = torch.tensor([FPS_ID, MOTION_BUCKET_ID, COND_AUG], device=device)
            vector = self.timestep(values).reshape(1, -1).to(dtype)

            # Single Euler EDM step from zero noise at sigma=700 (v-prediction with EDM c_noise): the result is
            # c_out * network(0, c_noise)
            c_out = -SIGMA / math.sqrt(SIGMA**2 + 1.0)
            c_noise = torch.full((T,), 0.25 * math.log(SIGMA), device=device)
            x = torch.cat([torch.zeros_like(z_left), z_left, z_warped, latent_mask.to(dtype)], dim=1)
            out = self.unet(
                x,
                timesteps=c_noise,
                context=context,
                y=vector,
                num_video_frames=T,
                image_only_indicator=torch.zeros((1, T), device=device, dtype=dtype),
                inpainting_mask=latent_mask[:, 0],
            )
            z = (out * c_out / SCALE_FACTOR).to(dtype)
            del x, out, z_left, z_warped
            image = self.decode(z)
        return ((image.float() + 1) * 0.5).clamp(0, 1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decodes all frames together, as in M2SVid. If that runs out of GPU memory, frames are decoded in shorter
        overlapping groups (also for later calls)."""
        T = z.shape[0]
        while True:
            n = min(self.decode_frames or T, T)
            try:
                return self._decode_groups(z, n)
            except torch.OutOfMemoryError:
                if n <= 1:
                    raise
            # Outside the except block, so the activations held by the traceback are released
            self.decode_frames = max(n // 2, 1)
            torch.cuda.empty_cache()

    def _decode_groups(self, z: torch.Tensor, n: int) -> torch.Tensor:
        T = z.shape[0]
        if n >= T:
            return self.decoder(z, timesteps=T)
        out = []
        for start in range(0, T, n):
            context = min(DECODE_CONTEXT, n)
            lo, hi = max(start - context, 0), min(start + n + context, T)
            image = self.decoder(z[lo:hi], timesteps=hi - lo)
            out.append(image[start - lo : start - lo + min(n, T - start)])
        return torch.cat(out)


def _per_frames(module: nn.Module, x: torch.Tensor, chunk: int = ENCODE_CHUNK) -> torch.Tensor:
    return torch.cat([module(x[i : i + chunk]) for i in range(0, x.shape[0], chunk)])


def _closing(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    p = kernel_size // 2
    dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=p)
    return -F.max_pool2d(-dilated, kernel_size, stride=1, padding=p)


def _extend_residual(residual: torch.Tensor, valid: torch.Tensor, size: int = RESIDUAL_SIZE) -> torch.Tensor:
    """Low-pass residual from the valid pixels, extended into the invalid ones (normalized box filtering).
    Fades to 0 where there are too few valid pixels nearby."""
    num, den = residual * valid, valid
    for _ in range(2):
        num = F.avg_pool2d(num, size, stride=1, padding=size // 2, count_include_pad=False)
        den = F.avg_pool2d(den, size, stride=1, padding=size // 2, count_include_pad=False)
    min_den = 0.05
    return num / den.clamp(min=min_den) * (den.clamp(max=min_den) / min_den)


def _tile_starts(size: int, tile: int, overlap: int) -> list[int]:
    if size <= tile:
        return [0]
    count = math.ceil((size - overlap) / (tile - overlap))
    stride = (size - tile) / (count - 1)
    return [round(i * stride) for i in range(count)]


def _tile_weight(tile: int, overlap: int, device: torch.device) -> torch.Tensor:
    ramp = torch.ones(tile, device=device)
    if overlap > 0:
        edge = torch.linspace(0, 1, overlap + 2, device=device)[1:-1]
        ramp[:overlap] = edge
        ramp[-overlap:] = edge.flip(0)
    return ramp[:, None] * ramp[None, :]


class M2SVidInpainter:
    """EyeInpainter model interface: infer(x, mask, reference) with right-eye orientation inputs."""

    needs_reference = True
    # Frames per inpainting sequence (EyeInpainter); M2SVid was trained with up to 25. Shorter sequences are fine
    seq_len = 25
    variable_length = True

    def __init__(self, model: M2SVidModel, tile_size: int, overlap: int):
        self.model = model
        self.tile_size = tile_size
        self.overlap = overlap
        self.mask_blur = SeparableGaussianFilter2d(1, kernel_size=BLEND_SIZE, padding=BLEND_SIZE // 2)

    def to(self, device: torch.device) -> "M2SVidInpainter":
        self.model.to(device)
        self.mask_blur.to(device)
        return self

    @torch.inference_mode()
    def infer(self, x: torch.Tensor, mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """x: (N, 3, h, w) rendered eye, mask: (N, 1, h, w) hole mask, reference: (N, 3, h, w) source view.
        N frames of one video. Returns x with the holes filled."""
        N, _, h, w = x.shape
        mask = (mask > 0.5).float()
        mask = (_closing(mask, MASK_CLOSING) + mask).clamp(0, 1)
        warped = torch.where(mask > 0.5, 0.0, x.float())
        mask = F.max_pool2d(mask, MASK_DILATION, stride=1, padding=MASK_DILATION // 2)

        # Pad to a multiple of 64 and at least to the tile size where the frame is smaller
        tile = min(self.tile_size, math.ceil(max(h, w) / 64) * 64)
        H = max(math.ceil(h / 64) * 64, tile)
        W = max(math.ceil(w / 64) * 64, tile)
        pad = (0, W - w, 0, H - h)
        warped_p = F.pad(warped, pad, mode="replicate")
        reference_p = F.pad(reference.float(), pad, mode="replicate")
        mask_p = F.pad(mask, pad, mode="constant", value=0.0)

        overlap = min(self.overlap, tile // 2)
        weight = _tile_weight(tile, overlap, x.device)
        acc = torch.zeros((N, 3, H, W), device=x.device)
        acc_weight = torch.zeros((1, 1, H, W), device=x.device)
        any_mask = mask_p.amax(dim=(0, 1))
        for y0 in _tile_starts(H, tile, overlap):
            for x0 in _tile_starts(W, tile, overlap):
                ys, xs = slice(y0, y0 + tile), slice(x0, x0 + tile)
                if not bool(any_mask[ys, xs].any()):
                    continue
                out = self.model(reference_p[:, :, ys, xs], warped_p[:, :, ys, xs], mask_p[:, :, ys, xs])
                acc[:, :, ys, xs] += out * weight
                acc_weight[:, :, ys, xs] += weight
        covered = (acc_weight[:, :, :h, :w] > 0).float()
        filled = (acc / acc_weight.clamp(min=1e-6))[:, :, :h, :w]
        # The generated view can differ slightly in color and brightness from the rendered eye (VAE), which shows
        # as a seam at the hole border. Correct the low frequencies with the difference around the holes
        filled = filled + _extend_residual(x.float() - filled, (1 - mask) * covered)

        soft = (self.mask_blur(mask) + mask).clamp(0, 1) * covered
        return torch.lerp(x.float(), filled, soft)


def load_m2svid(full_attention: bool, device: torch.device) -> M2SVidInpainter:
    url = M2SVID_URLS[full_attention]
    checkpoint_dir = path.join(torch.hub.get_dir(), "checkpoints")
    checkpoint_path = path.join(checkpoint_dir, path.basename(url))
    if not path.exists(checkpoint_path):
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.hub.download_url_to_file(url, checkpoint_path, progress=True)
    model = M2SVidModel(full_attention=full_attention).eval()
    if device.type == "cuda":
        # Half precision before loading, to limit CPU memory (the checkpoint is half precision)
        model = model.half()
    model.load_checkpoint(checkpoint_path)
    return M2SVidInpainter(model, TILE_SIZE, TILE_OVERLAP).to(device)
