import hashlib
import math
import os
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import replace
from os import path
from typing import Any

import torch
import torch.nn.functional as F

from nunif.device import autocast, create_device
from nunif.models import load_model

from ..inpaint_utils import load_image_inpaint_model, load_video_inpaint_model
from .layers import composite
from .render import EyePair, HoleSettings

# Sequence length of the video inpainting models, unless the model has seq_len (never shorter than this)
VIDEO_SEQ = 12

# Rowan3D's model is only distributed inside the installer zip of its GitHub release
ROWAN3D_URL = "https://github.com/Rowan3D/iw3-inpaint/releases/download/v1.0.1/iw3-inpaint-installer.zip"
ROWAN3D_MEMBER = "iw3-inpaint-installer/models/Rowan_High-Depth_Inpaint_e789-Medium.pth"
ROWAN3D_SHA256 = "484e2d2707c5a44b1fe3b3af76289dc9be411e25755f885459168ebcabc475ca"
ROWAN3D_FILE = "rowan3d_high_depth_inpaint_e789_medium.pth"


def _load_iw3_light(video: bool, device_id: int) -> Any:
    if video:
        return load_video_inpaint_model(None, device_id=device_id)
    return load_image_inpaint_model(None, device_id=device_id)


def _fetch_rowan3d() -> str:
    """Path of the Rowan3D checkpoint in the torch hub directory, extracted from the release zip on first use."""
    checkpoint_dir = path.join(torch.hub.get_dir(), "checkpoints")
    model_path = path.join(checkpoint_dir, ROWAN3D_FILE)
    if path.exists(model_path):
        return model_path
    os.makedirs(checkpoint_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=checkpoint_dir) as tmp_dir:
        zip_path = path.join(tmp_dir, "installer.zip")
        torch.hub.download_url_to_file(ROWAN3D_URL, zip_path, progress=True)
        tmp_model = path.join(tmp_dir, ROWAN3D_FILE)
        sha256 = hashlib.sha256()
        with zipfile.ZipFile(zip_path) as zf, zf.open(ROWAN3D_MEMBER) as src, open(tmp_model, "wb") as dst:
            while chunk := src.read(1 << 20):
                sha256.update(chunk)
                dst.write(chunk)
        if sha256.hexdigest() != ROWAN3D_SHA256:
            raise RuntimeError(f"{ROWAN3D_URL}: unexpected checkpoint hash {sha256.hexdigest()}")
        shutil.move(tmp_model, model_path)
    return model_path


def _load_rowan3d(video: bool, device_id: int) -> Any:
    # The import registers the architecture. There is only a video model; for images, infer() repeats the frame
    from .models import nt_video_inpaint_v2  # noqa: F401

    model, _ = load_model(_fetch_rowan3d(), device_ids=[device_id], weights_only=True)
    return model.eval()


def _m2svid_loader(full_attention: bool) -> Callable[[bool, int], Any]:
    def load(video: bool, device_id: int) -> Any:
        from .m2svid import load_m2svid

        return load_m2svid(full_attention, create_device(device_id))

    return load


# Inpainting model name -> loader(video, device_id). Models take (x, mask) through infer(), like iw3's models.
# Models with needs_reference also take the source view rendered into the eye window: infer(x, mask, reference)
INPAINT_MODELS: dict[str, Callable[[bool, int], Any]] = {
    # iw3's default (light_inpaint_v1 / light_video_inpaint_v1)
    "iw3_light": _load_iw3_light,
    # Rowan3D/iw3-inpaint: larger model trained for wide disocclusions
    "rowan3d_high_depth": _load_rowan3d,
    # google-research/m2svid: Stable Video Diffusion based stereo inpainting, with full attention for hole tokens
    "m2svid": _m2svid_loader(True),
    "m2svid_no_full_attention": _m2svid_loader(False),
}
DEFAULT_INPAINT_MODEL = "iw3_light"
# Models that need EyePair.center
REFERENCE_MODELS = frozenset({"m2svid", "m2svid_no_full_attention"})
# Default inpainting resolution limit (pixels per eye) of models that are too slow at full resolution
DEFAULT_MAX_PIXELS = {"m2svid": 512 * 512, "m2svid_no_full_attention": 512 * 512}


def load_inpaint_model(name: str, video: bool, device_id: int) -> Any:
    if name not in INPAINT_MODELS:
        raise ValueError(f"unknown inpainting model {name!r}; choose from {', '.join(INPAINT_MODELS)}")
    return INPAINT_MODELS[name](video, device_id)


def prepare_mask(hole: torch.Tensor, settings: HoleSettings) -> torch.Tensor:
    """hole: (N, 1, h, w) in right-eye orientation, where the background side of a hole is on the right."""
    mask = (hole > settings.threshold).float()
    r = max(settings.background_dilation, 0)
    mask = F.max_pool2d(F.pad(mask, (r, 0, 0, 0)), (1, r + 1), stride=1)
    d = max(settings.dilation, 0)
    return F.max_pool2d(mask, d * 2 + 1, stride=1, padding=d)


class EyeInpainter:
    """Fills the disoccluded regions of rendered eye crops with an inpainting model (see INPAINT_MODELS).

    In video mode, frames are inpainted in sequences of VIDEO_SEQ frames (or the model's seq_len) that overlap by
    `overlap` frames on both sides, so output is delayed. Call flush() at scene cuts and at the end.

    max_pixels: eye crops with more pixels are inpainted at reduced resolution, to limit GPU memory
    blend_size: blend width (output pixels) when compositing a reduced resolution result. odd number
    offload: keep queued frames in CPU memory instead of GPU memory
    """

    def __init__(
        self,
        device: torch.device,
        video: bool,
        holes: HoleSettings,
        overlap: int = 3,
        max_pixels: int | None = None,
        blend_size: int = 7,
        offload: bool = False,
        model: str = DEFAULT_INPAINT_MODEL,
    ):
        if not 0 <= overlap < VIDEO_SEQ // 2:
            raise ValueError(f"overlap must be in [0, {VIDEO_SEQ // 2 - 1}]")
        if blend_size < 1 or blend_size % 2 == 0:
            raise ValueError("blend_size must be a positive odd number")
        device_id = (device.index or 0) if device.type == "cuda" else -1
        self.model = load_inpaint_model(model, video, device_id)
        self.needs_reference = bool(getattr(self.model, "needs_reference", False))
        if video:
            self.seq, self.context = int(getattr(self.model, "seq_len", VIDEO_SEQ)), overlap
        else:
            self.seq, self.context = 1, 0
        self.device = device
        self.holes = holes
        self.max_pixels = max_pixels
        self.blend_size = blend_size
        self.offload = offload
        self.queue: list[EyePair] = []
        # Leading frames of the queue that are context only (already returned, or padding)
        self.done = 0

    def _infer(self, x: torch.Tensor, mask: torch.Tensor, reference: torch.Tensor | None) -> torch.Tensor:
        with autocast(device=self.device):
            if reference is None:
                return self.model.infer(x, mask)
            return self.model.infer(x, mask, reference)

    def _inpaint_eye(
        self,
        eyes: list[torch.Tensor],
        holes: list[torch.Tensor],
        flip: bool,
        references: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Returns half precision results."""
        x = torch.stack(eyes).to(self.device).half()
        hole = torch.stack(holes).to(self.device).float()
        if float(hole.max()) <= self.holes.threshold:
            # Nothing to inpaint (e.g. every hole was filled from the background plate)
            return x
        ref = torch.stack(references).to(self.device).half() if references is not None else None
        if flip:
            # The models are trained for right-eye holes
            x, hole = x.flip(-1), hole.flip(-1)
            ref = ref.flip(-1) if ref is not None else None
        mask = prepare_mask(hole, self.holes)
        N, _, h, w = x.shape
        if self.max_pixels is None or h * w <= self.max_pixels:
            out = self._infer(x.float(), mask, ref.float() if ref is not None else None).clamp(0, 1).half()
        else:
            # Full resolution work is done one frame at a time to limit memory
            scale = math.sqrt(self.max_pixels / (h * w))
            size = (max(round(h * scale), 2), max(round(w * scale), 2))

            def downscale(t: torch.Tensor) -> torch.Tensor:
                return torch.cat(
                    [
                        F.interpolate(
                            t[i : i + 1].float(), size=size, mode="bilinear", antialias=True, align_corners=False
                        )
                        for i in range(N)
                    ]
                )

            x_small = downscale(x)
            mask_small = (F.interpolate(mask, size=size, mode="area") > 0).float()
            out_small = self._infer(x_small, mask_small, downscale(ref) if ref is not None else None)
            del x_small
            out = torch.empty_like(x)
            for i in range(N):
                up = F.interpolate(out_small[i : i + 1].float(), size=(h, w), mode="bilinear", align_corners=False)
                m = mask[i : i + 1]
                # Keep full resolution pixels outside the holes
                k = self.blend_size
                soft = F.avg_pool2d(m, k, stride=1, padding=k // 2, count_include_pad=False)
                soft = (soft + m).clamp(0, 1)
                out[i] = torch.lerp(x[i : i + 1].float(), up, soft).clamp(0, 1)[0].half()
        return out.flip(-1) if flip else out

    def _inpaint(self, frames: list[EyePair]) -> list[EyePair]:
        left_holes = [f.left_hole for f in frames if f.left_hole is not None]
        right_holes = [f.right_hole for f in frames if f.right_hole is not None]
        assert len(left_holes) == len(frames) and len(right_holes) == len(frames)
        references = None
        if self.needs_reference:
            references = [f.center for f in frames if f.center is not None]
            assert len(references) == len(frames), "this inpainting model needs EyePair.center"
        left = self._inpaint_eye([f.left for f in frames], left_holes, flip=True, references=references)
        right = self._inpaint_eye([f.right for f in frames], right_holes, flip=False, references=references)
        out = []
        for i, f in enumerate(frames):
            eye_l, eye_r = left[i], right[i]
            if f.left_fg is not None and f.right_fg is not None:
                eye_l = composite(eye_l, f.left_fg.to(eye_l.device))
                eye_r = composite(eye_r, f.right_fg.to(eye_r.device))
            out.append(
                replace(
                    f,
                    left=eye_l,
                    right=eye_r,
                    left_hole=None,
                    right_hole=None,
                    center=None,
                    left_fg=None,
                    right_fg=None,
                )
            )
        return out

    @torch.inference_mode()
    def push(self, frame: EyePair) -> list[EyePair]:
        assert frame.left_hole is not None and frame.right_hole is not None
        store = torch.device("cpu") if self.offload else frame.left.device
        frame = replace(
            frame,
            left=frame.left.half().to(store),
            right=frame.right.half().to(store),
            left_hole=frame.left_hole.half().to(store),
            right_hole=frame.right_hole.half().to(store),
            center=frame.center.half().to(store) if frame.center is not None else None,
            left_fg=frame.left_fg.half().to(store) if frame.left_fg is not None else None,
            right_fg=frame.right_fg.half().to(store) if frame.right_fg is not None else None,
            left_alpha=frame.left_alpha.half().to(store) if frame.left_alpha is not None else None,
            right_alpha=frame.right_alpha.half().to(store) if frame.right_alpha is not None else None,
        )
        if not self.queue:
            self.queue = [frame] * self.context
            self.done = self.context
        self.queue.append(frame)
        if len(self.queue) < self.seq:
            return []
        out = self._inpaint(self.queue)[self.done : self.seq - self.context]
        self.queue = self.queue[self.seq - 2 * self.context :]
        self.done = self.context
        return out

    @torch.inference_mode()
    def flush(self) -> list[EyePair]:
        count = len(self.queue)
        if count <= self.done:
            self.queue = []
            return []
        frames = self.queue
        if not getattr(self.model, "variable_length", False):
            frames = frames + [frames[-1]] * (self.seq - count)
        out = self._inpaint(frames)[self.done : count]
        self.queue = []
        return out
