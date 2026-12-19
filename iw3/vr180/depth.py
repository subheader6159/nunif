import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nunif.device import autocast
from nunif.models import load_model
from nunif.utils.ui import TorchHubDir

from ..convergence_estimator import SOD_URL
from ..depth_models.depth_pro2_model import DepthPro2Model, batch_preprocess, load_fov_estimator
from ..hub_dir import HUB_MODEL_DIR
from .tilt import tilt_histogram

STATS_WIDTH = 128


@dataclass(frozen=True)
class AnalysisSettings:
    # Quantile of inverse depth taken as the nearest content (ignores a few outlier pixels)
    near_quantile: float = 0.998
    # Inverse depth quantile of the subject when no salient object is found (center weighted)
    subject_quantile: float = 0.6
    # Width of the center weighting, as a fraction of the image width
    subject_center_sigma: float = 0.3
    saliency_threshold: float = 0.5
    # Below this fraction of salient pixels, the center weighted estimate is used
    min_salient_fraction: float = 0.002


@dataclass(frozen=True)
class FrameStats:
    index: int
    shot: int
    focal: float  # focal length / image width
    near: float  # focal-normalized inverse depth of the nearest content
    subject: float  # focal-normalized inverse depth of the subject
    tilt: torch.Tensor | None = None  # see tilt.tilt_histogram


def focal_from_fov(hfov: float, vfov: float, height: int, width: int) -> float:
    """Normalized focal length (f / width) from the FOV of the shorter side, as Depth Pro 2 does."""
    if width >= height:
        return 0.5 * (height / width) / math.tan(math.radians(vfov) / 2)
    return 0.5 / math.tan(math.radians(hfov) / 2)


def hfov_from_focal(focal: float) -> float:
    return math.degrees(2 * math.atan(0.5 / focal))


def weighted_quantile(values: torch.Tensor, weights: torch.Tensor, q: float) -> float:
    values, order = values.flatten().sort()
    cw = weights.flatten()[order].cumsum(0)
    i = int(torch.searchsorted(cw, cw[-1] * q).clamp(max=values.numel() - 1).item())
    return float(values[i].item())


def center_weighted_subject(invd: torch.Tensor, settings: AnalysisSettings) -> float:
    h, w = invd.shape
    sh = max(round(STATS_WIDTH * h / w), 1)
    small = F.interpolate(invd[None, None], size=(sh, STATS_WIDTH), mode="area")[0, 0]
    ys = torch.linspace(-0.5, 0.5, sh, device=invd.device) * (sh / STATS_WIDTH)
    xs = torch.linspace(-0.5, 0.5, STATS_WIDTH, device=invd.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    weight = torch.exp(-(xx**2 + yy**2) / (2 * settings.subject_center_sigma**2))
    return weighted_quantile(small, weight, settings.subject_quantile)


class SubjectEstimator:
    """Subject depth from iw3's salient object detection model (the one used by --convergence-mode sod_v1)."""

    def __init__(self, device: torch.device, settings: AnalysisSettings):
        device_id = (device.index or 0) if device.type == "cuda" else -1
        self.settings = settings
        with TorchHubDir(HUB_MODEL_DIR):
            model, _ = load_model(SOD_URL, device_ids=[device_id], weights_only=True)
        self.model = model.eval().fuse()
        self.device = device

    @torch.inference_mode()
    def saliency(self, rgb: torch.Tensor, invd: torch.Tensor) -> torch.Tensor:
        """rgb: (3, H, W), invd: (h, w). Returns the salient object probability (h, w)."""
        lo, hi = invd.min(), invd.max()
        depth = ((invd - lo) / (hi - lo).clamp(min=1e-6))[None, None]
        with autocast(self.device):
            saliency, _ = self.model.infer(rgb.unsqueeze(0), depth)
        return F.interpolate(saliency.float(), size=invd.shape, mode="bilinear", align_corners=False)[0, 0]

    @torch.inference_mode()
    def __call__(self, rgb: torch.Tensor, invd: torch.Tensor) -> float:
        """rgb: (3, H, W), invd: (h, w). Returns the subject inverse depth in invd units."""
        saliency = self.saliency(rgb, invd)
        mask = saliency > self.settings.saliency_threshold
        if mask.float().mean() < self.settings.min_salient_fraction:
            return center_weighted_subject(invd, self.settings)
        return weighted_quantile(invd[mask], saliency[mask], 0.5)


class DepthEstimator:
    """Depth Pro 2: temporally consistent focal-normalized inverse depth, plus FOV estimation."""

    def __init__(self, model: DepthPro2Model, analysis: AnalysisSettings | None = None):
        """model: a loaded DepthPro2Model (not the streaming-only variant)."""
        if model.model is None:
            raise RuntimeError("DepthPro2 model is not loaded")
        self.model = model
        self.device: torch.device = model.device
        self.resolution: int = model.resolution
        self.fov_model = load_fov_estimator(self.device)
        self.analysis = analysis or AnalysisSettings()
        self.subject_model = SubjectEstimator(self.device, self.analysis)

    @classmethod
    def load(
        cls, model_type: str, resolution: int, gpu: int, analysis: AnalysisSettings | None = None
    ) -> "DepthEstimator":
        model = DepthPro2Model(model_type).load(gpu=gpu, resolution=resolution)
        if model.model is None:
            raise RuntimeError(f"Failed to load {model_type}")
        return cls(model, analysis)

    def to(self, device: torch.device) -> None:
        """Move the models, e.g. to the CPU while another model needs the GPU. `self.device` stays the compute
        device, so move them back before inference."""
        for module in (self.model.model, self.fov_model, self.subject_model.model):
            if module is not None:
                module.to(device)

    @torch.inference_mode()
    def estimate_fov(self, x: torch.Tensor) -> tuple[float, float]:
        """x: (3, H, W). Returns (hfov, vfov) in degrees."""
        xn = batch_preprocess(x.unsqueeze(0).to(self.device), self.resolution)
        fov = self.fov_model(xn)[0].float()
        return float(fov[0].item()), float(fov[1].item())

    @torch.inference_mode()
    def infer_image(self, x: torch.Tensor) -> torch.Tensor:
        """x: (3, H, W). Returns (h, w) focal-normalized inverse depth."""
        out = self.model.infer(x, streaming=False)
        assert torch.is_tensor(out)
        return out.squeeze(0).float()

    @torch.inference_mode()
    def analyze(self, x: torch.Tensor, index: int, shot: int, invd: torch.Tensor | None = None) -> FrameStats:
        hfov, vfov = self.estimate_fov(x)
        focal = focal_from_fov(hfov, vfov, x.shape[-2], x.shape[-1])
        if invd is None:
            invd = self.infer_image(x)
        near = float(torch.quantile(invd.flatten(), self.analysis.near_quantile).item())
        subject = self.subject_model(x, invd)
        tilt = tilt_histogram(invd, focal)
        return FrameStats(index=index, shot=shot, focal=focal, near=near, subject=subject, tilt=tilt)

    @torch.inference_mode()
    def stream(self, x: torch.Tensor) -> torch.Tensor | None:
        """x: (3, H, W). Returns finished frames (N, h, w) or None. Output is delayed."""
        out = self.model.infer(x, streaming=True)
        return None if out is None else out.squeeze(1).float()

    @torch.inference_mode()
    def flush(self) -> torch.Tensor | None:
        out = self.model.flush()
        self.model.reset()
        return None if out is None else out.squeeze(1).float()
