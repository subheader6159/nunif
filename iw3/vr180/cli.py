import argparse
import os
import sys
from os import path
from typing import TYPE_CHECKING

from nunif.utils.image_loader import IMG_EXTENSIONS
from nunif.utils.video import VIDEO_EXTENSIONS, pyav_init_cuda_primary_context

from .. import models  # noqa: F401
from ..depth_models.depth_pro2_model import DepthPro2Model
from .render import STEREO_MODELS
from .stereo import StereoSettings

if TYPE_CHECKING:
    from .depth import AnalysisSettings
    from .pipeline import RenderOptions

LOW_VRAM_INPAINT_MAX_PIXELS = 1280 * 800


def odd_int(value: str) -> int:
    v = int(value)
    if v < 1 or v % 2 == 0:
        raise argparse.ArgumentTypeError(f"{value} is not a positive odd number")
    return v


def create_parser() -> argparse.ArgumentParser:
    from .depth import AnalysisSettings
    from .pipeline import RenderOptions
    from .render import HoleSettings

    S, A, H, R = StereoSettings, AnalysisSettings, HoleSettings, RenderOptions
    parser = argparse.ArgumentParser(
        description="Render 2D images/videos as VR180 (180x180 equirectangular, side-by-side) stereo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", type=str, required=True, help="input image, video or directory")
    parser.add_argument("--output", "-o", type=str, required=True, help="output file or directory")
    parser.add_argument("--yes", "-y", action="store_true", help="overwrite existing output files")
    parser.add_argument("--gpu", "-g", type=int, default=0, help="GPU device id. -1 for CPU")
    parser.add_argument("--start-time", type=str, help="start time (hh:mm:ss, mm:ss or ss)")
    parser.add_argument("--end-time", type=str, help="end time (hh:mm:ss, mm:ss or ss)")

    g = parser.add_argument_group("depth and analysis")
    g.add_argument(
        "--depth-model",
        type=str,
        default="DepthPro2_B",
        choices=list(DepthPro2Model.MODEL_NAMES.keys()),
        help="depth model",
    )
    g.add_argument("--resolution", type=int, default=512, help="depth model input resolution (short side)")
    g.add_argument("--no-autocrop", action="store_true", help="disable letterbox/pillarbox removal")
    g.add_argument("--no-scene-detect", action="store_true", help="disable scene cut detection")
    g.add_argument("--disable-scene-cache", action="store_true", help="do not reuse or save scene detection results")
    g.add_argument("--analysis-fps", type=float, default=R.analysis_fps, help="frames per second sampled for analysis")
    g.add_argument(
        "--smooth-sec", type=float, default=R.smooth_sec, help="temporal smoothing of stereo parameters (seconds)"
    )
    g.add_argument(
        "--near-quantile",
        type=float,
        default=A.near_quantile,
        help="inverse depth quantile taken as the nearest content. lower ignores more outlier pixels",
    )
    g.add_argument(
        "--subject-quantile",
        type=float,
        default=A.subject_quantile,
        help="inverse depth quantile of the subject when no salient object is found",
    )
    g.add_argument(
        "--subject-center-sigma",
        type=float,
        default=A.subject_center_sigma,
        help="center weighting width (image width scale) when no salient object is found",
    )
    g.add_argument(
        "--saliency-threshold", type=float, default=A.saliency_threshold, help="salient object detection threshold"
    )
    g.add_argument(
        "--min-salient-fraction",
        type=float,
        default=A.min_salient_fraction,
        help="below this fraction of salient pixels, the center weighted subject estimate is used",
    )

    g = parser.add_argument_group("stereo")
    g.add_argument("--ipd", type=float, default=S.ipd, help="interpupillary distance in meters")
    g.add_argument(
        "--min-distance",
        type=float,
        default=S.min_distance,
        help="minimum apparent distance of the nearest content (meters)",
    )
    g.add_argument(
        "--hard-limit-ratio",
        type=float,
        default=S.hard_limit_ratio,
        help="per-pixel hard limit of the apparent distance, as a ratio of --min-distance",
    )
    g.add_argument(
        "--depth-strength",
        type=float,
        default=S.strength,
        help="stereo baseline multiplier. scales the whole scene closer (higher) or farther (lower). 1 = natural",
    )
    g.add_argument(
        "--roundness",
        type=float,
        default=S.roundness,
        help="depth-to-width ratio of the subject relative to reality. 1 = natural, higher exaggerates depth",
    )
    g.add_argument(
        "--bg-compress",
        type=float,
        default=S.bg_compress,
        help="depth exponent ratio behind the subject. lower values flatten the background",
    )
    g.add_argument(
        "--bg-knee",
        type=float,
        default=S.knee,
        help="softness of the transition between subject and background depth (log inverse depth)",
    )
    g.add_argument("--min-gamma", type=float, default=S.min_gamma, help="lower limit of the subject depth exponent")
    g.add_argument("--max-gamma", type=float, default=S.max_gamma, help="upper limit of the subject depth exponent")
    g.add_argument(
        "--max-hyper", type=float, default=S.max_hyper, help="maximum baseline boost for shots without near content"
    )
    g.add_argument(
        "--far-boost-distance",
        type=float,
        default=S.far_boost_distance,
        help="shots whose nearest content would appear farther than this (meters) get a baseline boost",
    )
    g.add_argument(
        "--stereo-model",
        type=str,
        default=R.stereo_model,
        choices=list(STEREO_MODELS),
        help="stereo view synthesis model",
    )
    g.add_argument(
        "--edge-dilation", type=int, nargs="+", default=[2, 1], help="depth edge dilation loop count. <x> <y> or <xy>"
    )

    g = parser.add_argument_group("holes and inpainting")
    g.add_argument("--no-inpaint", action="store_true", help="disable disocclusion inpainting")
    g.add_argument(
        "--hole-span",
        type=float,
        default=H.span,
        help="adjacent pixels farther apart than this after warping (depth map pixels) leave a hole",
    )
    g.add_argument(
        "--hole-min-width",
        type=int,
        default=H.min_width,
        help="holes narrower than this (depth map pixels) are not inpainted",
    )
    g.add_argument(
        "--hole-threshold", type=float, default=H.threshold, help="minimum hole coverage of an output pixel to inpaint"
    )
    g.add_argument("--hole-dilation", type=int, default=H.dilation, help="inpaint mask dilation (output pixels)")
    g.add_argument(
        "--hole-bg-dilation",
        type=int,
        default=H.background_dilation,
        help="extra inpaint mask dilation toward the background side (output pixels)",
    )
    g.add_argument(
        "--inpaint-overlap-frames",
        type=int,
        default=R.inpaint_overlap_frames,
        help="context frames on each side of a video inpainting sequence",
    )
    g.add_argument(
        "--inpaint-blend-size",
        type=odd_int,
        default=R.inpaint_blend_size,
        help="blend width (output pixels, odd) for --inpaint-max-pixels results",
    )

    g = parser.add_argument_group("output")
    g.add_argument("--fov", type=float, help="fixed display horizontal FOV in degrees. auto when omitted")
    g.add_argument("--fov-min", type=float, default=R.fov_min, help="lower limit of the auto display FOV")
    g.add_argument("--fov-max", type=float, default=R.fov_max, help="upper limit of the auto display FOV")
    g.add_argument("--eye-size", type=int, help="output size per eye. overrides the automatic size")
    g.add_argument(
        "--eye-size-low-fps", type=int, default=R.eye_size_low_fps, help="automatic eye size up to --high-fps-threshold"
    )
    g.add_argument(
        "--eye-size-high-fps",
        type=int,
        default=R.eye_size_high_fps,
        help="automatic eye size above --high-fps-threshold",
    )
    g.add_argument(
        "--high-fps-threshold", type=float, default=R.high_fps_threshold, help="frame rate that selects the eye size"
    )
    g.add_argument("--supersample", type=int, default=R.supersample, help="supersampling factor")
    g.add_argument("--edge-feather", type=float, default=R.edge_feather, help="window edge feather width (width scale)")
    g.add_argument("--max-fps", type=float, default=R.max_fps, help="maximum output frame rate")
    g.add_argument("--video-codec", type=str, help="video codec. default: hevc_nvenc if available, else libx265")
    g.add_argument("--crf", type=int, default=R.crf, help="constant rate factor (qp for NVENC)")
    g.add_argument("--preset", type=str, help="encoder preset. default: p6 for NVENC, medium for libx265")
    g.add_argument("--nvenc-tune", type=str, default=R.nvenc_tune, help="NVENC tune")
    g.add_argument(
        "--pix-fmt", type=str, default=R.pix_fmt, choices=["yuv420p10le", "yuv420p"], help="output pixel format"
    )

    g = parser.add_argument_group("GPU memory")
    g.add_argument(
        "--no-bframes",
        action="store_true",
        help="disable B-frames. saves about 1.5 GB of GPU memory with NVENC at 8K. output files get larger",
    )
    g.add_argument(
        "--nvenc-zero-delay",
        action="store_true",
        help="NVENC returns frames without delay, so fewer stay in GPU memory",
    )
    g.add_argument(
        "--inpaint-offload", action="store_true", help="keep frames waiting for inpainting in CPU memory. slower"
    )
    g.add_argument(
        "--inpaint-max-pixels",
        type=int,
        help=(
            "inpaint at reduced resolution when an eye's picture has more pixels than this. inpainted areas get softer"
        ),
    )
    g.add_argument(
        "--low-vram",
        action="store_true",
        help=(
            "shorthand for --no-bframes --nvenc-zero-delay --inpaint-offload --inpaint-max-pixels "
            f"{LOW_VRAM_INPAINT_MAX_PIXELS} (needed for 90 degree output on an 8 GB GPU)"
        ),
    )
    return parser


def list_inputs(input_path: str) -> list[str]:
    if path.isdir(input_path):
        extensions = set(IMG_EXTENSIONS) | set(VIDEO_EXTENSIONS)
        return sorted(
            path.join(input_path, f) for f in os.listdir(input_path) if path.splitext(f)[1].lower() in extensions
        )
    return [input_path]


def build_options(args: argparse.Namespace) -> tuple["RenderOptions", "AnalysisSettings"]:
    """RenderOptions and AnalysisSettings from parsed command line arguments."""
    from .depth import AnalysisSettings
    from .pipeline import RenderOptions
    from .render import HoleSettings

    options = RenderOptions(
        settings=StereoSettings(
            ipd=args.ipd,
            min_distance=args.min_distance,
            hard_limit_ratio=args.hard_limit_ratio,
            strength=args.depth_strength,
            roundness=args.roundness,
            bg_compress=args.bg_compress,
            max_hyper=args.max_hyper,
            far_boost_distance=args.far_boost_distance,
            knee=args.bg_knee,
            min_gamma=args.min_gamma,
            max_gamma=args.max_gamma,
        ),
        eye_size=args.eye_size,
        eye_size_low_fps=args.eye_size_low_fps,
        eye_size_high_fps=args.eye_size_high_fps,
        high_fps_threshold=args.high_fps_threshold,
        supersample=args.supersample,
        edge_feather=args.edge_feather,
        fov=args.fov,
        fov_min=args.fov_min,
        fov_max=args.fov_max,
        stereo_model=args.stereo_model,
        inpaint=not args.no_inpaint,
        holes=HoleSettings(
            span=args.hole_span,
            min_width=args.hole_min_width,
            threshold=args.hole_threshold,
            dilation=args.hole_dilation,
            background_dilation=args.hole_bg_dilation,
        ),
        inpaint_overlap_frames=args.inpaint_overlap_frames,
        inpaint_blend_size=args.inpaint_blend_size,
        edge_dilation=args.edge_dilation,
        no_bframes=args.no_bframes or args.low_vram,
        nvenc_zero_delay=args.nvenc_zero_delay or args.low_vram,
        inpaint_offload=args.inpaint_offload or args.low_vram,
        inpaint_max_pixels=(
            args.inpaint_max_pixels
            if args.inpaint_max_pixels is not None or not args.low_vram
            else LOW_VRAM_INPAINT_MAX_PIXELS
        ),
        autocrop=not args.no_autocrop,
        scene_detect=not args.no_scene_detect,
        scene_cache=not args.disable_scene_cache,
        analysis_fps=args.analysis_fps,
        smooth_sec=args.smooth_sec,
        max_fps=args.max_fps,
        video_codec=args.video_codec,
        crf=args.crf,
        preset=args.preset,
        nvenc_tune=args.nvenc_tune,
        pix_fmt=args.pix_fmt,
        start_time=args.start_time,
        end_time=args.end_time,
    )
    analysis = AnalysisSettings(
        near_quantile=args.near_quantile,
        subject_quantile=args.subject_quantile,
        subject_center_sigma=args.subject_center_sigma,
        saliency_threshold=args.saliency_threshold,
        min_salient_fraction=args.min_salient_fraction,
    )
    return options, analysis


def main() -> None:
    args = create_parser().parse_args()

    from nunif.device import create_device

    from .depth import DepthEstimator
    from .pipeline import FrameRenderer, make_output_path, process_image, process_video

    options, analysis = build_options(args)
    inputs = list_inputs(args.input)
    if not inputs:
        print(f"{args.input}: no input files", file=sys.stderr)
        sys.exit(1)

    estimator = DepthEstimator.load(args.depth_model, args.resolution, args.gpu, analysis)
    renderer = FrameRenderer(options, create_device(args.gpu))
    for input_path in inputs:
        is_video = path.splitext(input_path)[1].lower() in VIDEO_EXTENSIONS
        output_path = make_output_path(input_path, args.output, is_video)
        if path.exists(output_path) and not args.yes:
            y = input(f"File '{output_path}' already exists. Overwrite? [y/N]").lower()
            if y not in {"y", "ye", "yes"}:
                continue
        if is_video:
            info = process_video(input_path, output_path, estimator, renderer, options)
        else:
            info = process_image(input_path, output_path, estimator, renderer, options)
        summary = ", ".join(f"{k}={v:.3g}" for k, v in info.items())
        print(f"{output_path}: {summary}")


if __name__ == "__main__":
    pyav_init_cuda_primary_context()
    main()
