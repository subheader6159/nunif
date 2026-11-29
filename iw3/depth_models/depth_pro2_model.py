import importlib
import os
import shutil
import sys
import threading
from os import path
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from nunif.device import device_is_mps, device_is_xpu
from nunif.utils.downloader import ArchiveDownloader, CheckpointDownloader

from ..base_depth_model import HUB_MODEL_DIR, BaseDepthModel
from ..dilation import dilate_edge, edge_dilation_is_enabled

# The upstream repository has no hubconf.py, so its source archive is downloaded at a pinned commit.
CODE_COMMIT = "aa389cbb0b74341664ed663a0966c859905cd6c0"
CODE_URL = f"https://github.com/apple-aiml-research/ml-depth-pro-2/archive/{CODE_COMMIT}.zip"
CODE_DIR = path.join(HUB_MODEL_DIR, f"apple-aiml-research_ml-depth-pro-2_{CODE_COMMIT[:12]}")
DEBUG_CODE_DIR = "../ml-depth-pro-2"

CHECKPOINT_URL_ROOT = "https://ml-site.cdn-apple.com/models/depth-pro-2"
CHECKPOINT_FILES = {
    "depthpro2-s": "depthpro2-s-bgcc6f8bg3.pt",
    "depthpro2-b": "depthpro2-b-xb7m9egktw.pt",
    "depthpro2-l": "depthpro2-l-tegstu7fim.pt",
    "depthpro2-h": "depthpro2-h-eivtm5w7m5.pt",
}
FOV_CHECKPOINT_FILE = "depthpro2-fov-ew55zg4kq7.pt"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_MULTIPLE = 32
MAX_ASPECT_RATIO = 4
DEFAULT_RESOLUTION = 512

WINDOW = 16
OVERLAP = 4
LOW_VRAM_WINDOW = 8
LOW_VRAM_OVERLAP = 2


def _code_dir() -> str:
    return path.abspath(DEBUG_CODE_DIR) if os.getenv("IW3_DEBUG") else CODE_DIR


def _has_code() -> bool:
    return path.exists(path.join(_code_dir(), "src", "depth_pro_2", "__init__.py"))


class _CodeDownloader(ArchiveDownloader):
    def handle(self, src: str) -> None:
        entries = os.listdir(src)
        if len(entries) != 1:
            raise RuntimeError(f"Unexpected archive layout: {CODE_URL}")
        tmp_dir = CODE_DIR + ".tmp"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        shutil.move(path.join(src, entries[0]), tmp_dir)
        if path.exists(CODE_DIR):
            shutil.rmtree(CODE_DIR)
        os.replace(tmp_dir, CODE_DIR)


def download_code(stop_event: threading.Event | None = None, tqdm_fn: Any = None) -> bool:
    if _has_code():
        return True
    if os.getenv("IW3_DEBUG"):
        raise FileNotFoundError(f"{_code_dir()} not found")
    downloader = _CodeDownloader(url=CODE_URL, name="Downloading ml-depth-pro-2", format="zip")
    return downloader.run(stop_event=stop_event, tqdm_fn=tqdm_fn)


def import_depth_pro_2() -> ModuleType:
    if not _has_code():
        raise FileNotFoundError(f"{_code_dir()} not found")
    src_dir = path.join(_code_dir(), "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return importlib.import_module("depth_pro_2")


def get_fov_checkpoint_path() -> str:
    return path.join(HUB_MODEL_DIR, "checkpoints", FOV_CHECKPOINT_FILE)


def download_fov_checkpoint(stop_event: threading.Event | None = None, tqdm_fn: Any = None) -> bool:
    if not download_code(stop_event=stop_event, tqdm_fn=tqdm_fn):
        return False
    if path.exists(get_fov_checkpoint_path()):
        return True
    downloader = CheckpointDownloader(
        url=f"{CHECKPOINT_URL_ROOT}/{FOV_CHECKPOINT_FILE}",
        dst_path=get_fov_checkpoint_path(),
        name="Downloading DepthPro2 FOV estimator",
    )
    return downloader.run(stop_event=stop_event, tqdm_fn=tqdm_fn)


def load_fov_estimator(device: torch.device) -> torch.nn.Module:
    """Load the FOV estimator, which takes ImageNet-normalized frames from `batch_preprocess`
    and returns (T, 2) horizontal and vertical FOV in degrees."""
    if not download_fov_checkpoint():
        raise RuntimeError("Failed to download the DepthPro2 FOV estimator")
    depth_pro_2 = import_depth_pro_2()
    fov_module = importlib.import_module(depth_pro_2.__name__ + ".network.fov")
    with torch.device(device):
        model = fov_module.FOVEstimator(precision=get_amp_dtype(device))
    state_dict = torch.load(get_fov_checkpoint_path(), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def get_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def batch_preprocess(x: torch.Tensor, resolution: int, limit_resolution: bool = False) -> torch.Tensor:
    # x: BCHW float 0-1
    x = x.to(torch.float32)
    H, W = x.shape[-2:]
    short_side = min(H, W)
    if limit_resolution and resolution > short_side:
        resolution = short_side
    scale = resolution / short_side
    new_h = max(round(H * scale / INPUT_MULTIPLE), 1) * INPUT_MULTIPLE
    new_w = max(round(W * scale / INPUT_MULTIPLE), 1) * INPUT_MULTIPLE

    # Limit aspect ratio to avoid OOM
    if new_h < new_w:
        new_w = min(new_w, MAX_ASPECT_RATIO * new_h)
    else:
        new_h = min(new_h, MAX_ASPECT_RATIO * new_w)

    if (new_h, new_w) != (H, W):
        antialias = not (device_is_mps(x.device) or device_is_xpu(x.device))
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=antialias)
        x = x.clamp(0, 1)

    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).reshape(1, 3, 1, 1)
    stdv = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).reshape(1, 3, 1, 1)
    return (x - mean) / stdv


def postprocess(
    inverse_depth: torch.Tensor,
    edge_dilation: int | tuple[int, int] = 0,
    alpha: torch.Tensor | list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    # inverse_depth: BHW -> B1HW
    out = torch.nan_to_num(inverse_depth.unsqueeze(1).to(torch.float32))
    if alpha is not None:
        out = BaseDepthModel.apply_alpha_mask(out, alpha, is_metric=False)
    if edge_dilation_is_enabled(edge_dilation):
        out = dilate_edge(out, edge_dilation)
    return out


def infer_images(model: Any, x: torch.Tensor, tta: bool = False) -> torch.Tensor:
    # Frames passed together attend to each other, so unrelated images run one at a time.
    outputs = []
    for i in range(x.shape[0]):
        frame = x[i : i + 1]
        out = model.predict_inverse_depth(frame)
        if tta:
            out_flip = model.predict_inverse_depth(torch.flip(frame, dims=[3]))
            out = (out + torch.flip(out_flip, dims=[2])) * 0.5
        outputs.append(out)
    return torch.cat(outputs, dim=0)


class DepthPro2Model(BaseDepthModel):
    MODEL_NAMES: dict[str, str] = {
        "DepthPro2_S": "depthpro2-s",
        "DepthPro2_B": "depthpro2-b",
        "DepthPro2_L": "depthpro2-l",
        "DepthPro2_H": "depthpro2-h",
    }
    # "buffered": overlapping clips, output is delayed until a clip is complete.
    # "unbuffered": one output per input frame, attending to the previous frames via KV cache.
    VIDEO_MODE = "buffered"

    def __init__(self, model_type: str):
        super().__init__(model_type)
        self.resolution = DEFAULT_RESOLUTION
        self.amp_dtype = torch.float32
        self.stream: Any = None
        self.stream_shape: torch.Size | None = None
        self.alpha_queue: list[torch.Tensor | None] = []

    def load_model(self, model_type: str, resolution: int | None = None, device: torch.device | None = None) -> Any:
        assert device is not None
        depth_pro_2 = import_depth_pro_2()
        config = depth_pro_2.PRESETS[self.MODEL_NAMES[model_type]]
        self.amp_dtype = get_amp_dtype(device)
        with torch.device(device):
            model = depth_pro_2.DepthPro2(
                backbone_preset=config.backbone_preset,
                reassembled_blocks=config.reassembled_blocks,
                cross_frame_blocks=config.cross_frame_blocks,
                dims_reassemble=config.dims_reassemble,
                dim_decoder=config.dim_decoder,
                # The focal length only scales depth, which is canceled by minmax normalization
                fov=False,
                precision=self.amp_dtype,
            )
        state_dict = torch.load(self.get_model_path(model_type), map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        self.resolution = resolution or DEFAULT_RESOLUTION
        return model

    def _set_amp(self, enable_amp: bool) -> None:
        self.model.precision = self.amp_dtype if enable_amp else torch.float32

    def reset_state(self) -> None:
        self.stream = None
        self.stream_shape = None
        self.alpha_queue.clear()

    def _open_stream(self, low_vram: bool) -> Any:
        if low_vram:
            window, overlap = LOW_VRAM_WINDOW, LOW_VRAM_OVERLAP
        else:
            window, overlap = WINDOW, OVERLAP
        return self.model.stream(window=window, overlap=overlap, mode=self.VIDEO_MODE)

    def _postprocess_stream_outputs(
        self, outputs: list[torch.Tensor], edge_dilation: int | tuple[int, int]
    ) -> torch.Tensor | None:
        if not outputs:
            return None
        alphas = [self.alpha_queue.pop(0) for _ in range(len(outputs))]
        return postprocess(torch.stack(outputs), edge_dilation=edge_dilation, alpha=alphas)

    def _infer_stream(
        self, x: torch.Tensor, alpha: torch.Tensor | None, edge_dilation: int | tuple[int, int], low_vram: bool
    ) -> torch.Tensor | None:
        outputs: list[torch.Tensor] = []
        for i in range(x.shape[0]):
            frame = x[i]
            if self.stream is not None and self.stream_shape != frame.shape and self.VIDEO_MODE == "unbuffered":
                # No frames are pending in unbuffered mode, so a new stream can start without flush
                self.stream = None
            if self.stream is None:
                self.stream = self._open_stream(low_vram)
                self.stream_shape = frame.shape
            self.alpha_queue.append(alpha[i : i + 1] if alpha is not None else None)
            outputs += [pred["inverse_depth"] for pred in self.stream.step(frame)]
        return self._postprocess_stream_outputs(outputs, edge_dilation)

    def _use_stream(self, streaming: bool) -> bool:
        return streaming

    @torch.inference_mode()
    def infer(
        self,
        x: torch.Tensor | Image.Image,
        tta: bool = False,
        low_vram: bool = False,
        enable_amp: bool = True,
        edge_dilation: int | tuple[int, int] = 0,
        depth_aa: bool = False,
        alpha: torch.Tensor | None = None,
        streaming: bool = False,
        **kwargs,
    ) -> torch.Tensor | None:
        if not torch.is_tensor(x):
            x = TF.to_tensor(x)
        assert torch.is_tensor(x)
        is_batch = x.ndim == 4
        if not is_batch:
            x = x.unsqueeze(0)
        if alpha is not None and alpha.ndim == 3:
            alpha = alpha.unsqueeze(0)

        self._set_amp(enable_amp)
        x = batch_preprocess(x.to(self.device), self.resolution, limit_resolution=self.limit_resolution)

        if self._use_stream(streaming):
            out = self._infer_stream(x, alpha, edge_dilation=edge_dilation, low_vram=low_vram)
            if out is not None and not is_batch and self.VIDEO_MODE == "unbuffered":
                out = out.squeeze(0)
            return out

        out = postprocess(infer_images(self.model, x, tta=tta), edge_dilation=edge_dilation, alpha=alpha)
        return out if is_batch else out.squeeze(0)

    @torch.inference_mode()
    def flush(
        self,
        enable_amp: bool = True,
        edge_dilation: int | tuple[int, int] = 0,
        depth_aa: bool = False,
        **kwargs,
    ) -> torch.Tensor | None:
        if self.stream is None:
            return None
        self._set_amp(enable_amp)
        outputs = [pred["inverse_depth"] for pred in self.stream.flush()]
        self.stream = None
        self.stream_shape = None
        return self._postprocess_stream_outputs(outputs, edge_dilation)

    def compile(self) -> None:
        # Clip length and KV cache length vary between calls, so torch.compile is not used.
        pass

    def clear_compiled_model(self) -> None:
        pass

    order: int = 25

    @classmethod
    def get_name(cls) -> str:
        return "DepthPro2"

    @classmethod
    def download(
        cls,
        model_type: str,
        stop_event: threading.Event | None = None,
        tqdm_fn: Any = None,
    ) -> bool:
        if not download_code(stop_event=stop_event, tqdm_fn=tqdm_fn):
            return False
        return super().download(model_type, stop_event=stop_event, tqdm_fn=tqdm_fn)

    @classmethod
    def has_auto_download(cls, model_type: str) -> bool:
        return cls.supported(model_type)

    @classmethod
    def has_checkpoint_file(cls, model_type: str) -> bool:
        return cls.supported(model_type) and path.exists(cls.get_model_path(model_type))

    @classmethod
    def supported(cls, model_type: str) -> bool:
        return model_type in cls.MODEL_NAMES

    @classmethod
    def get_model_types(cls) -> list[str]:
        return list(cls.MODEL_NAMES.keys())

    @classmethod
    def get_model_path(cls, model_type: str) -> str:
        return path.join(HUB_MODEL_DIR, "checkpoints", CHECKPOINT_FILES[cls.MODEL_NAMES[model_type]])

    @classmethod
    def get_model_url(cls, model_type: str) -> str | None:
        return f"{CHECKPOINT_URL_ROOT}/{CHECKPOINT_FILES[cls.MODEL_NAMES[model_type]]}"

    @classmethod
    def is_desktop_supported(cls) -> bool:
        return False

    def is_metric(self) -> bool:
        return False

    def is_streaming(self) -> bool:
        return True

    def is_buffered(self) -> bool:
        return True

    @classmethod
    def multi_gpu_supported(cls, model_type: str) -> bool:
        return False

    @classmethod
    def force_update(cls) -> None:
        download_code()


class DepthPro2StreamModel(DepthPro2Model):
    MODEL_NAMES: dict[str, str] = {
        "DepthPro2_Stream_S": "depthpro2-s",
        "DepthPro2_Stream_B": "depthpro2-b",
        "DepthPro2_Stream_L": "depthpro2-l",
        "DepthPro2_Stream_H": "depthpro2-h",
    }
    VIDEO_MODE = "unbuffered"

    def _use_stream(self, streaming: bool) -> bool:
        return True

    order: int = 26

    @classmethod
    def get_name(cls) -> str:
        return "DepthPro2Stream"

    @classmethod
    def is_small(cls, model_type: str) -> bool:
        return model_type == "DepthPro2_Stream_S"

    @classmethod
    def is_desktop_supported(cls) -> bool:
        return True

    def is_image_supported(self) -> bool:
        return False

    def is_buffered(self) -> bool:
        return self.get_ema_buffer_size() > 1


def _bench(model_type: str = "DepthPro2_S", resolution: int = DEFAULT_RESOLUTION, n: int = 32) -> None:
    import time

    torch.cuda.reset_peak_memory_stats()
    model = DepthPro2Model(model_type) if "Stream" not in model_type else DepthPro2StreamModel(model_type)
    model.load(gpu=0, resolution=resolution)
    x = torch.rand((1, 3, 1080, 1920), device=model.device)
    outputs = 0
    for _ in range(4):
        model.infer(x, streaming=True)
    model.reset()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        out = model.infer(x, streaming=True)
        if out is not None:
            outputs += 1 if out.ndim == 3 else out.shape[0]
    out = model.flush()
    if out is not None:
        outputs += out.shape[0]
    torch.cuda.synchronize()
    assert outputs == n, (outputs, n)
    fps = round(n / (time.time() - t), 2)
    max_vram_mb = int(torch.cuda.max_memory_allocated() / (1024 * 1024))
    print(f"{model_type} resolution={resolution}: {fps} FPS, max VRAM {max_vram_mb}MB")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", type=str, default="DepthPro2_S")
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    args = parser.parse_args()
    _bench(args.model_type, args.resolution)
