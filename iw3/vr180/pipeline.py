import bisect
import gc
import math
import os
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from os import path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from nunif.utils import shot_boundary_detection as SBD
from nunif.utils import video as VU
from nunif.utils.autocrop import AutoCrop
from nunif.utils.ui import TorchHubDir

from .. import scene_boundary_cache as SceneBoundaryCache
from ..dilation import dilate_edge, edge_dilation_is_enabled
from ..hub_dir import HUB_MODEL_DIR
from .depth import DepthEstimator, FrameStats, hfov_from_focal
from .inpaint import DEFAULT_INPAINT_MODEL, REFERENCE_MODELS, EyeInpainter
from .layers import MatteLayerSettings, composite, forward_warp, matte_layer
from .matting import SubjectMatting, subject_mask
from .plate import (
    BackgroundPlate,
    LayerView,
    PlateFill,
    PlateSamples,
    PlateSettings,
    SeenBackground,
    align_background,
    build_plate,
    layer_view,
    load_lama,
    seen_background,
)
from .render import (
    EyePair,
    HoleSettings,
    MLBWWarper,
    RenderGeometry,
    compose_sbs,
    compose_sbs_over,
    eye_alpha,
    hole_mask,
    mlbw_divergence,
    render_eye,
    render_mask,
    shift_fields,
)
from .stabilize import DepthStabilizer
from .stereo import ShotMapping, StereoSettings, disparity_pixels, make_shot_mapping
from .surround import (
    ShotInput,
    Surround,
    SurroundSettings,
    aligned_median,
    box_blur,
    build_surrounds,
    dilate,
    erp360_canvas,
    push_pull_fill,
    ray_cosine,
    remove_subject,
    salient_mask,
)
from .tilt import pitch_from_histogram

OUTPUT_SUFFIX = "_180_LR"
# Frames with at least this fraction of flattened pixels are counted in DepthLimitReport
DEPTH_LIMIT_REPORT_FRACTION = 0.001
# The rendered background plate is used again while its layers have moved less than this (source pixels)
PLATE_VIEW_TOLERANCE = 0.05


@dataclass
class RenderOptions:
    settings: StereoSettings
    eye_size: int | None = None
    # Automatic eye size. Quest 2 decoder limits for HEVC: 8K at 30 fps, 5.7K at 60 fps
    eye_size_low_fps: int = 3840
    eye_size_high_fps: int = 2880
    high_fps_threshold: float = 30.5
    supersample: int = 2
    edge_feather: float = 0.015
    fov: float | None = None
    # Camera tilt in degrees, > 0 looking down: the picture is shown that far below eye level. Measured from the
    # depth map when auto_pitch is set (see tilt.py)
    pitch: float = 0.0
    auto_pitch: bool = True
    # A camera that looks down so far that the bottom of the picture is past straight down, where VR180 has nothing:
    # the scene (picture and surround) is turned up until the picture fits
    fit_pitch: bool = True
    fov_min: float = 60.0
    fov_max: float = 90.0
    stereo_model: str = "mlbw_l2"
    # Upper limit of the stereo model's divergence (per-eye shift in % of the width, x2). iw3's MLBW models are trained
    # up to 10 and break up into vertical streaks far beyond it; content that needs more is flattened
    max_divergence: float = 10.0
    inpaint: bool = True
    inpaint_model: str = DEFAULT_INPAINT_MODEL
    # Render the subject's soft edges (hair, motion blur) as a separate foreground layer over the inpainted
    # background, from an alpha matte of the subject (MatAnyone 2)
    soft_edges: bool = False
    # Smooth the depth over time along the picture's motion (optical flow), against shimmering edges in video
    stabilize_depth: bool = True
    # Video from a static camera: build the background behind the moving foreground once per shot and fill
    # disocclusions from it; the inpainting model only fills what the plate does not have (see plate.py)
    background_plate: bool = False
    # (3, H, W) the scene of the video without the people in it, for the plate: the background the video never shows
    background_picture: torch.Tensor | None = None
    plate: PlateSettings = field(default_factory=PlateSettings)
    holes: HoleSettings = field(default_factory=HoleSettings)
    inpaint_overlap_frames: int = 3
    inpaint_blend_size: int = 7
    # iw3's depth edge dilation (<x> <y> loop count); moves fine structures at object boundaries with the object
    edge_dilation: list[int] = field(default_factory=lambda: [2, 1])
    # GPU memory savings, needed for large output on small GPUs
    no_bframes: bool = False
    nvenc_zero_delay: bool = False
    inpaint_offload: bool = False
    inpaint_max_pixels: int | None = None
    autocrop: bool = True
    scene_detect: bool = True
    # Reuse/save scene boundaries in iw3's scene boundary cache
    scene_cache: bool = True
    analysis_fps: float = 2.0
    smooth_sec: float = 1.0
    max_fps: float = 60.0
    video_codec: str | None = None
    crf: int = 20
    preset: str | None = None
    nvenc_tune: str = "hq"
    pix_fmt: str = "yuv420p10le"
    start_time: str | None = None
    end_time: str | None = None
    # Static surround (prototype). None = black around the video window
    surround: SurroundSettings | None = None
    # A finished 360x180 or 180x180 equirect panorama (3, H, W) for the surround, with the frame in the center at the
    # display FOV (see surround_canvas_*). When given, the surround is not outpainted here
    surround_panorama: torch.Tensor | None = None


def display_focal(fov_deg: float) -> float:
    """Normalized display focal length (f / width)."""
    return 0.5 / math.tan(math.radians(fov_deg) / 2)


def clamp_fov(fov: float, options: RenderOptions) -> float:
    if options.fov is not None:
        return options.fov
    return min(max(fov, options.fov_min), options.fov_max)


@dataclass
class DepthLimitReport:
    """Frames where content was flattened to keep the stereo model within options.max_divergence."""

    frames: int = 0
    limited_frames: int = 0
    # Apparent distance (m) below which content was flattened
    distance: float | None = None

    def message(self, name: str) -> str | None:
        if not self.limited_frames or self.distance is None:
            return None
        return (
            f"{name}: in {self.limited_frames} of {self.frames} frames, content nearer than {self.distance:.2f} m was "
            "flattened to keep the stereo model within max_divergence (beyond it, it breaks up into vertical "
            "streaks). Increase min_distance, or lower depth_strength or roundness, to avoid it."
        )


class FrameRenderer:
    def __init__(self, options: RenderOptions, device: torch.device):
        self.options = options
        self.device = device
        self.warper = MLBWWarper(options.stereo_model, device)
        self.depth_limit = DepthLimitReport()
        self.matting: SubjectMatting | None = None
        self.stabilizer: DepthStabilizer | None = None
        self.views: tuple[BackgroundPlate, Any, list[LayerView], list[LayerView]] | None = None
        self.plate_fill = (
            PlateFill(-1.0, options.holes, options.plate),
            PlateFill(1.0, options.holes, options.plate),
        )
        if options.stabilize_depth:
            with TorchHubDir(HUB_MODEL_DIR):
                self.stabilizer = DepthStabilizer(device)
        if options.soft_edges:
            with TorchHubDir(HUB_MODEL_DIR):
                self.matting = SubjectMatting(device)

    @torch.inference_mode()
    def render(
        self,
        color: torch.Tensor,
        invd: torch.Tensor,
        mapping: ShotMapping,
        src_focal: float,
        fov: float,
        eye_size: int,
        q_max: float | None = None,
        new_shot: bool = True,
        plate: BackgroundPlate | None = None,
        pitch: float = 0.0,
    ) -> EyePair:
        """color: (3, H, W), invd: (h, w) focal-normalized inverse depth.
        q_max: largest apparent inverse distance (1/m) to give the stereo model room for. It should be constant for a
        video, so the model and its input scale are too. Default: the hard limit of the mapping.
        new_shot: the frame starts a shot (the subject matte is started over); frames are passed in order
        plate: background plate of the shot; disocclusions are filled from it before inpainting
        pitch: camera tilt in degrees, > 0 looking down"""
        color = color.float()
        H, W = color.shape[-2:]
        surround = self.options.surround
        geom = RenderGeometry(
            src_h=H,
            src_w=W,
            fov_deg=fov,
            eye_size=eye_size,
            supersample=self.options.supersample,
            edge_feather=surround.blend if surround is not None else self.options.edge_feather,
            pitch=pitch,
        )
        ipd = self.options.settings.ipd
        if self.stabilizer is not None:
            if new_shot:
                self.stabilizer.reset()
            invd = self.stabilizer(color, invd)
        p = invd.float() / src_focal
        q_max = mapping.q_limit if q_max is None else min(q_max, mapping.q_limit)
        h, w = p.shape
        cos_display = ray_cosine(w, h, geom.focal * w / W, p.device) if surround is not None else None
        if cos_display is not None:
            q_max = q_max / float(cos_display.min())

        def shift(p: torch.Tensor) -> torch.Tensor:
            """Per-eye shift in source pixels of scene inverse depth p (h, w)."""
            if cos_display is None:
                return disparity_pixels(mapping(p), geom.focal, ipd)
            # The surround maps depth along viewing rays, so the window does the same to match it at the seam:
            # real ray distance (source geometry) -> apparent ray distance -> apparent z (display geometry)
            q = mapping(p * ray_cosine(w, h, src_focal * w, p.device)) / cos_display
            return disparity_pixels(q, geom.focal, ipd)

        delta = shift(p)
        max_shift = disparity_pixels(torch.tensor(q_max), geom.focal, ipd).item()
        limit_shift = self.options.max_divergence * 0.5 * 0.01 * max(H, W)
        self.depth_limit.frames += 1
        if max_shift > limit_shift:
            max_shift = limit_shift
            self.depth_limit.distance = disparity_pixels(torch.tensor(1.0), geom.focal, ipd).item() / limit_shift
            if float((delta > limit_shift).float().mean()) > DEPTH_LIMIT_REPORT_FRACTION:
                self.depth_limit.limited_frames += 1
        divergence = mlbw_divergence(max_shift, H, W)
        depth = (delta / max_shift).clamp(0, 1)
        if edge_dilation_is_enabled(self.options.edge_dilation):
            depth = dilate_edge(depth[None, None], self.options.edge_dilation)[0, 0]
        delta = depth * max_shift

        fields_left = self.warper.fields(depth, divergence, -1.0)
        fields_right = self.warper.fields(depth, divergence, 1.0)
        left, sg = render_eye(color, fields_left, geom)
        right, _ = render_eye(color, fields_right, geom)
        pair = EyePair(
            left=left,
            right=right,
            sg=sg,
            left_alpha=eye_alpha(fields_left, geom),
            right_alpha=eye_alpha(fields_right, geom),
        )
        if self.matting is not None:
            if new_shot or self.matting.processor is None:
                matte = self.matting.start(color, subject_mask(p, mapping.subject))
            else:
                matte = self.matting.step(color)
            fg, delta_fg = matte_layer(color.clamp(0, 1), delta, matte, MatteLayerSettings())
            no_shift = shift_fields(torch.zeros_like(delta), 1.0, W)
            pair.left_fg, _ = render_eye(forward_warp(fg, delta_fg, -1.0), no_shift, geom)
            pair.right_fg, _ = render_eye(forward_warp(fg, delta_fg, 1.0), no_shift, geom)
            if not self.options.inpaint:
                pair.left, pair.right = composite(pair.left, pair.left_fg), composite(pair.right, pair.right_fg)
                pair.left_fg = pair.right_fg = None
        if self.options.inpaint:
            delta_depth = delta * (delta.shape[-1] / W)
            hole_left = hole_mask(delta_depth, -1.0, self.options.holes)
            hole_right = hole_mask(delta_depth, 1.0, self.options.holes)
            pair.left_hole = render_mask(hole_left, geom)
            pair.right_hole = render_mask(hole_right, geom)
            if plate is not None:
                deltas = []
                for layer in plate.layers:
                    layer_invd = layer.invd.float()
                    if layer_invd.shape != p.shape:
                        size = tuple(p.shape)
                        layer_invd = torch.nn.functional.interpolate(layer_invd[None, None], size=size, mode="bilinear")
                        layer_invd = layer_invd[0, 0]
                    deltas.append((shift(layer_invd / src_focal) / max_shift).clamp(0, 1) * max_shift)
                views_left, views_right = self.plate_views(plate, deltas, max_shift, divergence, geom)
                fill_left, fill_right = self.plate_fill
                if new_shot:
                    fill_left.reset()
                    fill_right.reset()
                # The plate also fills the gaps that are too narrow for the inpainting model
                gaps = replace(self.options.holes, min_width=1)
                pair.left, pair.left_hole = fill_left(
                    pair.left,
                    color,
                    hole_mask(delta_depth, -1.0, gaps),
                    pair.left_hole,
                    delta,
                    fields_left,
                    views_left,
                    geom,
                )
                pair.right, pair.right_hole = fill_right(
                    pair.right,
                    color,
                    hole_mask(delta_depth, 1.0, gaps),
                    pair.right_hole,
                    delta,
                    fields_right,
                    views_right,
                    geom,
                )
            if self.options.inpaint_model in REFERENCE_MODELS:
                pair.center, _ = render_eye(color, shift_fields(torch.zeros_like(delta), 1.0, W), geom)
        return pair

    def plate_views(
        self,
        plate: BackgroundPlate,
        deltas: list[torch.Tensor],
        max_shift: float,
        divergence: float,
        geom: RenderGeometry,
    ) -> tuple[list[LayerView], list[LayerView]]:
        """The plate's layers as the eyes show them. deltas: per-eye shift (h, w) of each layer in source pixels.
        The views of the last frame are used again while the layers have not moved."""
        key = (max_shift, divergence, geom)
        if self.views is not None and self.views[0] is plate and self.views[1] == key:
            left, right = self.views[2], self.views[3]
            if all(float((d - v.delta).abs().max()) <= PLATE_VIEW_TOLERANCE for d, v in zip(deltas, left)):
                return left, right
        left, right = [], []
        holes = self.options.holes
        for layer, delta in zip(plate.layers, deltas):
            depth = delta / max_shift
            left.append(layer_view(layer, delta, self.warper.fields(depth, divergence, -1.0), -1.0, geom, holes))
            right.append(layer_view(layer, delta, self.warper.fields(depth, divergence, 1.0), 1.0, geom, holes))
        self.views = (plate, key, left, right)
        return left, right

    def create_inpainter(self, video: bool) -> EyeInpainter | None:
        if not self.options.inpaint:
            return None
        with TorchHubDir(HUB_MODEL_DIR):
            return EyeInpainter(
                self.device,
                video=video,
                holes=self.options.holes,
                overlap=self.options.inpaint_overlap_frames,
                max_pixels=self.options.inpaint_max_pixels,
                blend_size=self.options.inpaint_blend_size,
                offload=self.options.inpaint_offload,
                model=self.options.inpaint_model,
            )


def make_output_path(input_path: str, output: str, is_video: bool) -> str:
    ext = ".mp4" if is_video else ".png"
    base = path.splitext(path.basename(input_path))[0]
    if path.isdir(output) or output.endswith(os.sep) or not path.splitext(output)[1]:
        return path.join(output, f"{base}{OUTPUT_SUFFIX}{ext}")
    root, out_ext = path.splitext(output)
    if OUTPUT_SUFFIX not in path.basename(root):
        root += OUTPUT_SUFFIX
    return root + out_ext


def load_image(input_path: str) -> torch.Tensor:
    with Image.open(input_path) as src:
        im: Image.Image = src.convert("RGBA") if src.mode in {"RGBA", "LA", "P"} else src.convert("RGB")
    if im.mode == "RGBA":
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im)
    return TF.to_tensor(im.convert("RGB"))


def plate_frame(x: torch.Tensor, settings: SurroundSettings) -> torch.Tensor:
    """(3, H, W) float frame -> uint8 CPU copy at most `plate_size` on the long side, for the surround plate."""
    h, w = x.shape[-2:]
    scale = min(settings.plate_size / max(h, w), 1.0)
    size = (max(round(h * scale), 1), max(round(w * scale), 1))
    small = torch.nn.functional.interpolate(x[None].float(), size=size, mode="area")[0]
    return (small.clamp(0, 1) * 255).round().to(torch.uint8).cpu()


def surround_settings(settings: SurroundSettings, output_path: str) -> SurroundSettings:
    if settings.cache_dir is not None:
        return settings
    return replace(settings, cache_dir=path.join(path.dirname(path.abspath(output_path)), "surround_cache"))


def compose_frame(pair: EyePair, eye_size: int, surrounds: dict[int, Surround] | None) -> torch.Tensor:
    if surrounds is None or pair.shot not in surrounds:
        return compose_sbs(pair.left, pair.right, pair.sg, eye_size, pair.left_alpha, pair.right_alpha)
    under_left, under_right = surrounds[pair.shot].eyes(pair.surround_shift, pair.surround_gain)
    return compose_sbs_over(pair.left, pair.right, pair.sg, under_left, under_right, pair.left_alpha, pair.right_alpha)


def shot_pitch(stats: list[FrameStats], options: RenderOptions) -> float:
    """Camera tilt in degrees: options.pitch, or measured from the depth maps of the frames (0 when they show no
    horizontal surface)."""
    if not options.auto_pitch:
        return options.pitch
    hists = [st.tilt for st in stats if st.tilt is not None]
    if not hists:
        return 0.0
    pitch = pitch_from_histogram(torch.stack(hists).mean(dim=0))
    return 0.0 if pitch is None else round(pitch, 1)


def view_pitch(pitch: float, fov: float, height: int, width: int, options: RenderOptions) -> float:
    """The tilt at which the picture is shown: the camera's, turned toward the horizon until the picture (height,
    width) shown at the horizontal `fov` ends at straight down (or up) at most."""
    if not options.fit_pitch:
        return pitch
    half = math.degrees(math.atan(height / width * math.tan(math.radians(fov) / 2)))
    limit = max(90.0 - half, 0.0)
    return max(min(pitch, limit), -limit)


def image_mapping(
    x: torch.Tensor, estimator: DepthEstimator, options: RenderOptions
) -> tuple[torch.Tensor, FrameStats, float, ShotMapping]:
    """Depth, statistics, display FOV and stereo mapping of a single image (3, H, W)."""
    invd = estimator.infer_image(x)
    stats = estimator.analyze(x, index=0, shot=0, invd=invd)
    fov = clamp_fov(hfov_from_focal(stats.focal), options)
    mapping = make_shot_mapping(
        subject=stats.subject / stats.focal,
        nearest=stats.near / stats.focal,
        magnification=stats.focal / display_focal(fov),
        settings=options.settings,
    )
    return invd, stats, fov, mapping


def convert_image(
    x: torch.Tensor,
    estimator: DepthEstimator,
    renderer: FrameRenderer,
    options: RenderOptions,
    cache_name: str = "image",
    cache_dir: str | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Render an image (3, H, W) as VR180. Returns the side-by-side frame (3, E, 2E) and a summary."""
    x = x.to(estimator.device)
    if options.autocrop:
        x = AutoCrop.from_image(x, mode="black").crop(x)
    invd, stats, fov, mapping = image_mapping(x, estimator, options)
    pitch = shot_pitch([stats], options)
    shown_pitch = view_pitch(pitch, fov, x.shape[-2], x.shape[-1], options)
    eye_size = options.eye_size or options.eye_size_low_fps
    surrounds = None
    if options.surround is not None:
        settings = options.surround
        if settings.cache_dir is None and cache_dir is not None:
            settings = replace(settings, cache_dir=cache_dir)
        shot = ShotInput(frames=[plate_frame(x, settings)], source_focal=stats.focal, mapping=mapping)
        surrounds = build_surrounds(
            {0: shot},
            fov,
            x.shape[-1],
            estimator,
            settings,
            options.settings.ipd,
            eye_size,
            cache_name=cache_name,
            external=options.surround_panorama,
            pitch=shown_pitch,
            lift=pitch - shown_pitch,
        )
    q_max = float(mapping(torch.tensor([stats.near / stats.focal]))[0]) / options.settings.hard_limit_ratio
    limited_frames = renderer.depth_limit.limited_frames
    pair = renderer.render(x, invd, mapping, stats.focal, fov, eye_size, q_max=q_max, pitch=shown_pitch)
    depth_limited = renderer.depth_limit.limited_frames > limited_frames
    inpainter = renderer.create_inpainter(video=False)
    if inpainter is not None:
        pair = inpainter.push(pair)[0]
    out = compose_frame(pair, eye_size, surrounds)
    return out, {
        "source_hfov": hfov_from_focal(stats.focal),
        "display_fov": fov,
        "pitch": pitch,
        "view_pitch": shown_pitch,
        "magnification": stats.focal / display_focal(fov),
        "subject_distance": stats.focal / stats.subject,
        "nearest_distance": stats.focal / max(stats.near, 1e-6),
        "baseline_scale": mapping.scale,
        "depth_limited": float(depth_limited),
    }


def process_image(
    input_path: str,
    output_path: str,
    estimator: DepthEstimator,
    renderer: FrameRenderer,
    options: RenderOptions,
) -> dict[str, float]:
    x = load_image(input_path)
    cache_dir = path.join(path.dirname(path.abspath(output_path)), "surround_cache")
    out, info = convert_image(
        x, estimator, renderer, options, cache_name=path.splitext(path.basename(input_path))[0], cache_dir=cache_dir
    )
    os.makedirs(path.dirname(path.abspath(output_path)), exist_ok=True)
    TF.to_pil_image(out.cpu()).save(output_path)
    if info["depth_limited"]:
        report = DepthLimitReport(frames=1, limited_frames=1, distance=renderer.depth_limit.distance)
        print(report.message(input_path), file=sys.stderr)
    return info


def surround_canvas_image(
    x: torch.Tensor, estimator: DepthEstimator, options: RenderOptions, width: int
) -> tuple[torch.Tensor, float, float]:
    """Canvas for panorama outpainting models: a 360x180 equirect (3, width // 2, width), green except for the image
    (3, H, W) straight ahead at the display FOV, as far below eye level as the camera looks down. Returns the canvas,
    the display FOV and the camera pitch."""
    settings = options.surround or SurroundSettings()
    x = x.to(estimator.device)
    if options.autocrop:
        x = AutoCrop.from_image(x, mode="black").crop(x)
    _, stats, fov, _ = image_mapping(x, estimator, options)
    pitch = shot_pitch([stats], options)
    plate = plate_frame(x, settings).to(estimator.device).float() / 255
    if settings.remove_subject:
        plate = remove_subject(plate, estimator, settings)
    return erp360_canvas(plate, fov, width, pitch=pitch), fov, pitch


def surround_canvas_video(
    input_path: str,
    estimator: DepthEstimator,
    options: RenderOptions,
    width: int,
    stop_event: threading.Event | None = None,
    tqdm_fn: Any = None,
    picture: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Like surround_canvas_image, for a video from a static camera. The frame is the median of sampled frames.
    The display FOV and pitch are the ones process_video uses with the same options (single shot).
    picture: (3, H, W) the scene of the video without the people in it. Aligned to the video's view, it takes the place
    of the people on the canvas."""
    settings = options.surround or SurroundSettings()
    options = replace(options, surround=settings, scene_detect=False)
    fps = get_output_fps(input_path, options.max_fps)
    vf = detect_crop_filter(input_path, options, estimator.device, stop_event, tqdm_fn)
    frames: dict[int, list[torch.Tensor]] = {}
    stats, frame_count = analyze_video(input_path, estimator, set(), vf, options, fps, stop_event, tqdm_fn, frames)
    if not stats or not frames:
        raise RuntimeError(f"{input_path}: no frames decoded")
    plan = build_plan(stats, frame_count, fps, options)
    picked = frames[0]
    step = max(len(picked) / max(settings.plate_frames, 1), 1.0)
    picked = [picked[int(i * step)] for i in range(min(len(picked), max(settings.plate_frames, 1)))]
    plate = aligned_median(picked, estimator.device)
    mask = salient_mask(plate, estimator, settings) if (settings.remove_subject or picture is not None) else None
    if mask is not None and picture is not None:
        background = F.interpolate(mask[None], size=(256, 256), mode="area")[0, 0] < 0.01
        aligned, error = align_background(picture, plate, background, estimator.device)
        if error <= options.plate.max_picture_error:
            # Everything the empty scene does not have: the people the subject mask missed, too
            other = ((plate - aligned).abs().mean(dim=0, keepdim=True) > 0.1).float()
            other = box_blur(dilate(other, max(round(settings.subject_margin * plate.shape[-1]), 1)), 4).clamp(0, 1)
            plate = torch.lerp(plate, aligned, torch.maximum(mask, other))
            mask = None
        else:
            print(
                f"{input_path}: the background picture does not fit the video (difference {error:.3f})", file=sys.stderr
            )
    if mask is not None and settings.remove_subject:
        plate = push_pull_fill(plate, mask)
    return erp360_canvas(plate, plan.display_fov, width, pitch=plan.pitch), plan.display_fov, plan.pitch


@dataclass
class ShotSamples:
    focal: float
    index: list[int]
    near: list[float]  # dilated over the smoothing window, so smoothing never lowers a sampled peak
    log_subject: list[float]


@dataclass
class VideoPlan:
    fps: float
    display_fov: float
    shots: dict[int, ShotSamples]
    smooth_frames: float
    # Camera tilt in degrees, > 0 looking down, and the tilt the picture is shown at (see view_pitch)
    pitch: float = 0.0
    view_pitch: float = 0.0

    def frame_mapping(self, index: int, shot: int, settings: StereoSettings) -> tuple[ShotMapping, float]:
        if shot not in self.shots:
            # Should not happen unless decoding differs between passes
            shot = min(self.shots.keys(), key=lambda s: abs(s - shot))
        samples = self.shots[shot]
        sigma = max(self.smooth_frames, 1.0)
        lo = bisect.bisect_left(samples.index, index - 2 * sigma)
        hi = bisect.bisect_right(samples.index, index + 2 * sigma)
        if lo >= hi:
            i = min(range(len(samples.index)), key=lambda i: abs(samples.index[i] - index))
            lo, hi = i, i + 1
        weights = [math.exp(-((samples.index[i] - index) ** 2) / (2 * sigma**2)) for i in range(lo, hi)]
        total = max(sum(weights), 1e-12)
        near = sum(w * samples.near[i] for w, i in zip(weights, range(lo, hi))) / total
        log_subject = sum(w * samples.log_subject[i] for w, i in zip(weights, range(lo, hi))) / total
        mapping = make_shot_mapping(
            subject=math.exp(log_subject) / samples.focal,
            nearest=near / samples.focal,
            magnification=samples.focal / display_focal(self.display_fov),
            settings=settings,
        )
        return mapping, samples.focal

    def content_q_max(self, settings: StereoSettings) -> float:
        """Largest apparent inverse distance (1/m) of the nearest content over the video, plus the same headroom the
        hard limit has over the comfort limit."""
        q_max = 0.0
        for shot, samples in self.shots.items():
            for index, near in zip(samples.index, samples.near):
                mapping, focal = self.frame_mapping(index, shot, settings)
                q_max = max(q_max, float(mapping(torch.tensor([near / focal]))[0]))
        return q_max / settings.hard_limit_ratio


def weighted_median(values: list[float], weights: list[float]) -> float:
    pairs = sorted(zip(values, weights))
    half = sum(weights) / 2
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= half:
            return v
    return pairs[-1][0]


def build_plan(stats: list[FrameStats], frame_count: int, fps: float, options: RenderOptions) -> VideoPlan:
    grouped: dict[int, list[FrameStats]] = {}
    for st in stats:
        grouped.setdefault(st.shot, []).append(st)
    shot_ids = sorted(grouped.keys())
    radius = 2 * max(options.smooth_sec * fps, 1.0)
    shots = {}
    shot_frames = []
    for i, shot in enumerate(shot_ids):
        samples = grouped[shot]
        focals = sorted(st.focal for st in samples)
        index = [st.index for st in samples]
        near = []
        for st in samples:
            lo = bisect.bisect_left(index, st.index - radius)
            hi = bisect.bisect_right(index, st.index + radius)
            near.append(max(samples[j].near for j in range(lo, hi)))
        shots[shot] = ShotSamples(
            focal=focals[len(focals) // 2],
            index=index,
            near=near,
            log_subject=[math.log(max(st.subject, 1e-6)) for st in samples],
        )
        end = grouped[shot_ids[i + 1]][0].index if i + 1 < len(shot_ids) else frame_count
        shot_frames.append(float(max(end - samples[0].index, 1)))
    fov = weighted_median([hfov_from_focal(shots[s].focal) for s in shot_ids], shot_frames)
    return VideoPlan(
        fps=fps,
        display_fov=clamp_fov(fov, options),
        pitch=shot_pitch(stats, options),
        shots=shots,
        smooth_frames=options.smooth_sec * fps,
    )


def make_fps_config(max_fps: float) -> Callable[[Any], VU.VideoOutputConfig]:
    def callback(metadata: Any) -> VU.VideoOutputConfig:
        fps = metadata.get_fps()
        if float(fps) > max_fps:
            fps = max_fps
        return VU.VideoOutputConfig(fps=fps)

    return callback


def get_output_fps(input_path: str, max_fps: float) -> float:
    fps = VU.VideoMetadata.from_file(input_path).get_fps()
    if fps is None:
        raise RuntimeError(f"{input_path}: unable to get the frame rate")
    return min(float(fps), max_fps)


def detect_scenes(
    input_path: str,
    options: RenderOptions,
    device: torch.device,
    stop_event: threading.Event | None = None,
    tqdm_fn: Any = None,
) -> set[int]:
    if not options.scene_detect:
        return set()
    segment_pts = None
    if options.scene_cache:
        segment_pts = SceneBoundaryCache.try_load_cache(
            input_path, max_fps=options.max_fps, start_time=options.start_time, end_time=options.end_time
        )
    if segment_pts is None:
        with TorchHubDir(HUB_MODEL_DIR):
            segment_pts = SBD.detect_boundary(
                input_path,
                max_fps=options.max_fps,
                device=device,
                start_time=options.start_time,
                end_time=options.end_time,
                stop_event=stop_event,
                tqdm_fn=tqdm_fn,
                tqdm_title=f"{path.basename(input_path)}: Scene Detection",
            )
        if options.scene_cache:
            SceneBoundaryCache.save_cache(
                input_path,
                segment_pts,
                max_fps=options.max_fps,
                start_time=options.start_time,
                end_time=options.end_time,
            )
    return set(segment_pts)


def detect_crop_filter(
    input_path: str,
    options: RenderOptions,
    device: torch.device,
    stop_event: threading.Event | None = None,
    tqdm_fn: Any = None,
) -> str:
    if not options.autocrop:
        return ""
    crop = AutoCrop.from_video_file(
        input_path,
        mode="black",
        device=device,
        stop_event=stop_event,
        tqdm_fn=tqdm_fn,
        tqdm_title=f"{path.basename(input_path)}: AutoCrop",
    ).get_crop()
    if crop is None:
        return ""
    x, y, w, h = crop
    return f"crop=x={x}:y={y}:w={w}:h={h}"


def analyze_video(
    input_path: str,
    estimator: DepthEstimator,
    segment_pts: set[int],
    vf: str,
    options: RenderOptions,
    fps: float,
    stop_event: threading.Event | None = None,
    tqdm_fn: Any = None,
    plate_frames: dict[int, list[torch.Tensor]] | None = None,
    backgrounds: dict[int, SeenBackground] | None = None,
) -> tuple[list[FrameStats], int]:
    """plate_frames: when given, filled with downscaled copies of the sampled frames of each shot.
    backgrounds: when given, filled with what each shot shows of its background, for the background plates."""
    interval = max(int(round(fps / options.analysis_fps)), 1)
    plate_interval = max(int(round(fps / options.plate.fps)), 1)
    stats: list[FrameStats] = []
    index = 0
    shot = 0
    shot_start = True
    last_sample = -interval
    samples: PlateSamples | None = None

    def finish_shot() -> None:
        nonlocal samples
        if backgrounds is not None and samples is not None and samples.colors:
            seen = seen_background(samples, estimator.device, options.plate)
            if seen is not None:
                backgrounds[shot] = seen
        samples = None

    def callback(frame: Any) -> None:
        nonlocal index, shot, shot_start, last_sample, samples
        if frame is None:
            return
        take_stats = shot_start or index - last_sample >= interval
        if backgrounds is not None and samples is None:
            samples = PlateSamples(plate_interval, options.plate)
        take_plate = samples is not None and samples.wants(index)
        if take_stats or take_plate:
            x = VU.to_tensor(frame, device=estimator.device)[:3].float()
            invd = estimator.infer_image(x) if take_plate else None
            if samples is not None and invd is not None:
                samples.add(index, x, invd)
            if take_stats:
                stats.append(estimator.analyze(x, index=index, shot=shot, invd=invd))
                if plate_frames is not None and options.surround is not None:
                    plate_frames.setdefault(shot, []).append(plate_frame(x, options.surround))
                last_sample = index
        shot_start = False
        if frame.pts in segment_pts:
            finish_shot()
            shot += 1
            shot_start = True
        index += 1

    VU.hook_frame(
        input_path,
        callback,
        config_callback=make_fps_config(options.max_fps),
        title=f"{path.basename(input_path)}: Analysis",
        vf=vf,
        start_time=options.start_time,
        end_time=options.end_time,
        device=estimator.device,
        stop_event=stop_event,
        tqdm_fn=tqdm_fn,
    )
    finish_shot()
    return stats, index


class ShotPlates:
    """The background plate of the shot that is being rendered. It is built when the shot starts."""

    def __init__(
        self,
        backgrounds: dict[int, SeenBackground],
        plan: VideoPlan,
        settings: PlateSettings,
        device: torch.device,
        picture: torch.Tensor | None = None,
    ):
        self.backgrounds = backgrounds
        self.picture = picture
        self.plan = plan
        self.settings = settings
        self.device = device
        with TorchHubDir(HUB_MODEL_DIR):
            self.lama = load_lama(device)
        self.shot: int | None = None
        self.plate: BackgroundPlate | None = None
        self.count = 0

    def get(self, shot: int) -> BackgroundPlate | None:
        if shot != self.shot:
            self.shot, self.plate = shot, None
            seen = self.backgrounds.get(shot)
            if seen is not None and shot in self.plan.shots:
                log_subject = sorted(self.plan.shots[shot].log_subject)
                subject = math.exp(log_subject[len(log_subject) // 2])
                with torch.inference_mode():
                    self.plate = build_plate(seen, subject, self.device, self.settings, self.lama, self.picture)
                # What building the plate used is needed by the inpainting model
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.count += self.plate is not None
        return self.plate


def make_codec_options(codec: str, options: RenderOptions, device: torch.device) -> dict[str, str]:
    if codec == "hevc_nvenc":
        opts = {
            "preset": options.preset or "p6",
            "tune": options.nvenc_tune,
            "rc": "constqp",
            "qp": str(options.crf),
            "profile": "main10" if options.pix_fmt == "yuv420p10le" else "main",
        }
        if options.no_bframes:
            opts["bf"] = "0"
        if options.nvenc_zero_delay:
            opts["delay"] = "0"
        if device.type == "cuda":
            opts["gpu"] = str(device.index or 0)
        return opts
    x265_params = "log-level=warning:high-tier=enabled"
    if options.no_bframes:
        x265_params += ":bframes=0"
    return {
        "preset": options.preset or "medium",
        "crf": str(options.crf),
        "x265-params": x265_params,
    }


def source_size(input_path: str, vf: str) -> tuple[int, int]:
    """(height, width) of the decoded frames, after the autocrop filter."""
    if vf.startswith("crop="):
        fields = dict(item.split("=") for item in vf[len("crop=") :].split(":"))
        return int(fields["h"]), int(fields["w"])
    meta = VU.VideoMetadata.from_file(input_path)
    return int(meta.height), int(meta.width)


def source_width(input_path: str, vf: str) -> int:
    """Width of the decoded frames, after the autocrop filter."""
    return source_size(input_path, vf)[1]


def select_video_codec(options: RenderOptions) -> str:
    if options.video_codec:
        return options.video_codec
    return "hevc_nvenc" if VU.has_nvenc() else "libx265"


class RenderCallback:
    def __init__(
        self,
        estimator: DepthEstimator,
        renderer: FrameRenderer,
        plan: VideoPlan,
        segment_pts: set[int],
        options: RenderOptions,
        eye_size: int,
        surrounds: dict[int, Surround] | None = None,
        plates: ShotPlates | None = None,
    ):
        self.plates = plates
        self.estimator = estimator
        self.renderer = renderer
        self.plan = plan
        self.q_max = plan.content_q_max(options.settings)
        self.surrounds = surrounds
        self.segment_pts = segment_pts
        self.options = options
        self.eye_size = eye_size
        self.queue: list[tuple[torch.Tensor, int, int]] = []
        self.index = 0
        self.shot = 0
        self.inpainter = renderer.create_inpainter(video=True)
        self.render_shot = 0

    def _compose(self, pairs: list[EyePair]) -> Iterator[torch.Tensor]:
        for pair in pairs:
            yield compose_frame(pair, self.eye_size, self.surrounds)

    def _render(self, depths: torch.Tensor | None) -> Iterator[torch.Tensor]:
        if depths is None:
            return
        for invd in depths:
            color, index, shot = self.queue.pop(0)
            if self.inpainter is not None and shot != self.render_shot:
                # Do not use frames across a scene cut as inpainting context
                yield from self._compose(self.inpainter.flush())
            surround = self.surrounds.get(shot) if self.surrounds is not None else None
            if surround is not None and (shot != self.render_shot or index == 0):
                surround.reset()
            new_shot = shot != self.render_shot
            self.render_shot = shot
            mapping, focal = self.plan.frame_mapping(index, shot, self.options.settings)
            pair = self.renderer.render(
                color,
                invd,
                mapping,
                focal,
                self.plan.display_fov,
                self.eye_size,
                q_max=self.q_max,
                new_shot=new_shot,
                plate=self.plates.get(shot) if self.plates is not None else None,
                pitch=self.plan.view_pitch,
            )
            pair.shot = shot
            if surround is not None and self.options.surround is not None:
                pair.surround_shift, pair.surround_gain = surround.update(color, self.options.surround)
            if self.inpainter is None:
                yield from self._compose([pair])
            else:
                yield from self._compose(self.inpainter.push(pair))

    def __call__(self, frame: Any) -> Iterator[torch.Tensor]:
        # A generator, so that each rendered 8K frame is encoded before the next one is rendered
        with torch.inference_mode():
            if frame is None:
                yield from self._render(self.estimator.flush())
                if self.inpainter is not None:
                    yield from self._compose(self.inpainter.flush())
                return
            x = VU.to_tensor(frame, device=self.estimator.device)[:3].float()
            self.queue.append((x.half(), self.index, self.shot))
            yield from self._render(self.estimator.stream(x))
            if frame.pts in self.segment_pts:
                yield from self._render(self.estimator.flush())
                self.shot += 1
            self.index += 1


def process_video(
    input_path: str,
    output_path: str,
    estimator: DepthEstimator,
    renderer: FrameRenderer,
    options: RenderOptions,
    stop_event: threading.Event | None = None,
    tqdm_fn: Any = None,
) -> dict[str, float]:
    """stop_event and tqdm_fn are passed to the video helpers, for cancellation and progress display."""

    def stopped() -> bool:
        return stop_event is not None and stop_event.is_set()

    device = estimator.device
    fps = get_output_fps(input_path, options.max_fps)
    if options.eye_size:
        eye_size = options.eye_size
    elif fps <= options.high_fps_threshold:
        eye_size = options.eye_size_low_fps
    else:
        eye_size = options.eye_size_high_fps
    segment_pts = detect_scenes(input_path, options, device, stop_event, tqdm_fn)
    if stopped():
        return {}
    vf = detect_crop_filter(input_path, options, device, stop_event, tqdm_fn)
    if stopped():
        return {}
    plate_frames: dict[int, list[torch.Tensor]] | None = {} if options.surround is not None else None
    backgrounds: dict[int, SeenBackground] | None = {} if options.background_plate and options.inpaint else None
    stats, frame_count = analyze_video(
        input_path, estimator, segment_pts, vf, options, fps, stop_event, tqdm_fn, plate_frames, backgrounds
    )
    if stopped():
        return {}
    if not stats:
        raise RuntimeError(f"{input_path}: no frames decoded")
    plan = build_plan(stats, frame_count, fps, options)
    plan.view_pitch = view_pitch(plan.pitch, plan.display_fov, *source_size(input_path, vf), options)
    plates = (
        ShotPlates(backgrounds, plan, options.plate, estimator.device, options.background_picture)
        if backgrounds
        else None
    )
    surrounds = None
    if options.surround is not None and plate_frames:
        settings = surround_settings(options.surround, output_path)
        inputs = {}
        for shot, samples in plan.shots.items():
            frames = plate_frames.get(shot, [])
            if not frames:
                continue
            step = max(len(frames) / max(settings.plate_frames, 1), 1.0)
            picked = [frames[int(i * step)] for i in range(min(len(frames), max(settings.plate_frames, 1)))]
            mapping, _ = plan.frame_mapping(samples.index[len(samples.index) // 2], shot, options.settings)
            inputs[shot] = ShotInput(frames=picked, source_focal=samples.focal, mapping=mapping)
        surrounds = build_surrounds(
            inputs,
            plan.display_fov,
            source_width=source_width(input_path, vf),
            estimator=estimator,
            settings=settings,
            ipd=options.settings.ipd,
            eye_size=eye_size,
            cache_name=path.splitext(path.basename(input_path))[0],
            external=options.surround_panorama,
            pitch=plan.view_pitch,
            lift=plan.pitch - plan.view_pitch,
        )
    codec = select_video_codec(options)
    estimator.model.reset()

    def config_callback(metadata: Any) -> VU.VideoOutputConfig:
        out_fps = metadata.get_fps()
        if float(out_fps) > options.max_fps:
            out_fps = options.max_fps
        return VU.VideoOutputConfig(
            fps=out_fps,
            container_format="mp4",
            video_codec=codec,
            pix_fmt=options.pix_fmt,
            options=make_codec_options(codec, options, device),
            container_options={"movflags": "+faststart"},
        )

    os.makedirs(path.dirname(path.abspath(output_path)), exist_ok=True)
    callback = RenderCallback(estimator, renderer, plan, segment_pts, options, eye_size, surrounds, plates)
    VU.process_video(
        input_path,
        output_path,
        frame_callback=callback,
        config_callback=config_callback,
        title=path.basename(input_path),
        vf=vf,
        start_time=options.start_time,
        end_time=options.end_time,
        device=device,
        stop_event=stop_event,
        tqdm_fn=tqdm_fn,
    )
    if stopped():
        return {}
    if callback.queue:
        print(f"{input_path}: {len(callback.queue)} frames were not rendered", file=sys.stderr)
    message = renderer.depth_limit.message(input_path)
    if message:
        print(message, file=sys.stderr)
    return {
        "display_fov": plan.display_fov,
        "pitch": plan.pitch,
        "view_pitch": plan.view_pitch,
        "shots": float(len(plan.shots)),
        "eye_size": float(eye_size),
        "depth_limited_frames": float(renderer.depth_limit.limited_frames),
        "background_plates": float(plates.count) if plates is not None else 0.0,
    }
