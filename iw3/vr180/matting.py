"""Subject alpha matte with MatAnyone 2 (pq-yang/MatAnyone2), streaming over the frames of a shot.

MatAnyone 2 needs a mask of the subject on the first frame of a shot. It is made from the depth map: everything
nearer than a multiple of the subject distance.
"""

import os
from os import path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

MATANYONE2_URL = "https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth"
CONFIG_DIR = path.join(path.dirname(__file__), "models", "matanyone2", "config")


def load_matanyone2(device: torch.device) -> Any:
    from .models.matanyone2.model.matanyone2 import MatAnyone2

    checkpoint_dir = path.join(torch.hub.get_dir(), "checkpoints")
    checkpoint_path = path.join(checkpoint_dir, path.basename(MATANYONE2_URL))
    if not path.exists(checkpoint_path):
        os.makedirs(checkpoint_dir, exist_ok=True)
        torch.hub.download_url_to_file(MATANYONE2_URL, checkpoint_path, progress=True)
    cfg = OmegaConf.load(path.join(CONFIG_DIR, "eval_matanyone_config.yaml"))
    assert isinstance(cfg, DictConfig)
    for key in ("defaults", "hydra"):
        cfg.pop(key, None)
    cfg.model = OmegaConf.load(path.join(CONFIG_DIR, "model", "base.yaml"))
    # The weights come from the checkpoint, not from ImageNet
    cfg.model.pretrained_resnet = False
    model = MatAnyone2(cfg, single_object=True).to(device).eval()
    model.load_weights(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return model


class SubjectMatting:
    """Alpha matte of the subject, frame by frame. Call start() on the first frame of a shot, then step().

    max_size: frames are matted with their short side at most this many pixels
    """

    def __init__(self, device: torch.device, max_size: int = 1024, warmup: int = 10):
        self.device = device
        self.model = load_matanyone2(device)
        self.max_size = max_size
        self.warmup = warmup
        self.processor: Any = None

    def _resize(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        scale = self.max_size / min(h, w)
        if scale >= 1:
            return x
        size = (round(h * scale), round(w * scale))
        return F.interpolate(x[None].float(), size=size, mode="area")[0]

    def _matte(self, output_prob: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
        alpha = self.processor.output_prob_to_mask(output_prob).float()
        return F.interpolate(alpha[None, None], size=size, mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)

    @torch.inference_mode()
    def start(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """image: (3, H, W) in [0, 1]; mask: (h, w) subject mask, any resolution. Returns the matte (H, W)."""
        from .models.matanyone2.inference.inference_core import InferenceCore

        self.processor = InferenceCore(self.model, cfg=self.model.cfg, device=self.device)
        x = self._resize(image.to(self.device).float())
        m = F.interpolate(mask[None, None].float().to(self.device), size=x.shape[-2:], mode="bilinear")[0, 0]
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            self.processor.step(x, (m > 0.5).float() * 255, objects=[1])
            for _ in range(self.warmup + 1):
                prob = self.processor.step(x, first_frame_pred=True)
        return self._matte(prob, tuple(image.shape[-2:]))

    @torch.inference_mode()
    def step(self, image: torch.Tensor) -> torch.Tensor:
        """image: (3, H, W) in [0, 1], the next frame of the shot. Returns the matte (H, W)."""
        assert self.processor is not None, "call start() first"
        x = self._resize(image.to(self.device).float())
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            prob = self.processor.step(x)
        return self._matte(prob, tuple(image.shape[-2:]))


def subject_mask(p: torch.Tensor, subject: float, factor: float = 2.0) -> torch.Tensor:
    """First-frame mask: content nearer than `factor` times the subject distance.
    p: (h, w) inverse depth, subject: inverse depth of the subject (same units)."""
    mask = (p > subject / factor).float()[None, None]
    # Remove specks and fill small holes
    mask = -F.max_pool2d(-F.max_pool2d(mask, 5, stride=1, padding=2), 5, stride=1, padding=2)
    mask = F.max_pool2d(-F.max_pool2d(-mask, 5, stride=1, padding=2), 5, stride=1, padding=2)
    return mask[0, 0]
