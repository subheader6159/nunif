import math
import os
from collections.abc import Callable
from dataclasses import replace
from typing import NamedTuple

import av
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from iw3.vr180.inpaint import INPAINT_MODELS, REFERENCE_MODELS, EyeInpainter
from iw3.vr180.render import (
    EyePair,
    HoleSettings,
    MLBWWarper,
    RenderGeometry,
    compose_sbs,
    get_sample_grid,
    hole_mask,
    mlbw_divergence,
    render_eye,
    shift_fields,
)
from iw3.vr180.stereo import ShotMapping, StereoSettings, disparity_pixels, make_shot_mapping
from tests.helpers.runner import run
from tests.helpers.smoke_data import ensure_smoke_data

EYE_SIZE = 512


class VR180PipelineSetup(NamedTuple):
    image: str
    video: str
    output_dir: str
    cli: list[str]


@pytest.fixture(scope="module")
def vr180_pipeline_setup(tmp_path_factory: pytest.TempPathFactory) -> VR180PipelineSetup:
    tmp_dir = tmp_path_factory.mktemp("vr180_pipeline")
    smoke_dir = str(tmp_dir / "smoke")
    output_dir = str(tmp_dir / "output")
    ensure_smoke_data(smoke_dir)
    return VR180PipelineSetup(
        image=os.path.join(smoke_dir, "sd.png"),
        video=os.path.join(smoke_dir, "sd.mkv"),
        output_dir=output_dir,
        cli=[
            "python",
            "-m",
            "iw3.vr180.cli",
            "-y",
            "-o",
            output_dir,
            "--depth-model",
            "DepthPro2_S",
            "--eye-size",
            str(EYE_SIZE),
        ],
    )


def test_vr180_pipeline_image(vr180_pipeline_setup: VR180PipelineSetup) -> None:
    run([*vr180_pipeline_setup.cli, "-i", vr180_pipeline_setup.image])
    output = os.path.join(vr180_pipeline_setup.output_dir, "sd_180_LR.png")
    with Image.open(output) as im:
        assert im.size == (EYE_SIZE * 2, EYE_SIZE)


@pytest.mark.parametrize("extra", [[], ["--background-plate"], ["--no-auto-pitch", "--pitch", "50"]])
def test_vr180_pipeline_video(vr180_pipeline_setup: VR180PipelineSetup, extra: list[str]) -> None:
    run([*vr180_pipeline_setup.cli, "-i", vr180_pipeline_setup.video, "--end-time", "1", *extra])
    output = os.path.join(vr180_pipeline_setup.output_dir, "sd_180_LR.mp4")
    with av.open(output) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == "hevc"
        assert stream.codec_context.pix_fmt == "yuv420p10le"
        assert (stream.codec_context.width, stream.codec_context.height) == (EYE_SIZE * 2, EYE_SIZE)
        frame = next(container.decode(video=0))
        rgb = frame.to_ndarray(format="rgb24")
        # Outside the window is black
        assert rgb[: EYE_SIZE // 8].max() <= 2


def measure_disparity(
    color: torch.Tensor, make_fields: Callable[[torch.Tensor, float], torch.Tensor], fov: float, distance: float
) -> tuple[float, float]:
    """Render a textured fronto-parallel plane and return (measured, expected) disparity in output pixels."""
    E = 1024
    ipd = 0.063
    H, W = color.shape[-2:]
    geom = RenderGeometry(src_h=H, src_w=W, fov_deg=fov, eye_size=E, supersample=2, edge_feather=0.0)
    q = torch.full((H, W), 1.0 / distance, device=color.device)
    delta = disparity_pixels(q, geom.focal, ipd)
    left, sg = render_eye(color, make_fields(delta, -1.0), geom)
    right, _ = render_eye(color, make_fields(delta, 1.0), geom)
    sbs = compose_sbs(left, right, sg, E)
    L, R = sbs[:, :, :E], sbs[:, :, E:]

    expected = 2 * math.atan(ipd * 0.5 / distance) * E / math.pi
    row, col = E // 2, E // 2 + round(expected / 2)
    half = 12
    patch = L[:, row - half : row + half, col - half : col + half]
    costs = []
    for s in range(0, 2 * math.ceil(expected) + 1):
        candidate = R[:, row - half : row + half, col - s - half : col - s + half]
        costs.append(float(((patch - candidate) ** 2).mean()))
    measured = min(range(len(costs)), key=lambda i: costs[i])
    return float(measured), expected


def make_plane_texture(H: int, W: int, device: torch.device | str = "cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    color = F.interpolate(torch.rand((1, 3, H // 4, W // 4), generator=g), size=(H, W), mode="bicubic")[0]
    return color.clamp(0, 1).to(device)


def test_vr180_render_disparity() -> None:
    # A plane at 2 m must have the angular disparity of a real plane at 2 m.
    color = make_plane_texture(180, 320)
    W = color.shape[-1]
    measured, expected = measure_disparity(color, lambda d, sign: shift_fields(d, sign, W), 60.0, 2.0)
    assert abs(measured - expected) <= 1.0


def test_vr180_mlbw_disparity() -> None:
    # Same as above, through the MLBW stereo model with the pipeline's input scaling
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    color = make_plane_texture(360, 640, device)
    H, W = color.shape[-2:]
    warper = MLBWWarper("mlbw_l2", device)
    focal = (W / 2) / math.tan(math.radians(60.0) / 2)
    max_shift = disparity_pixels(torch.tensor(1.25), focal, 0.063).item()
    divergence = mlbw_divergence(max_shift, H, W)

    def make_fields(delta: torch.Tensor, sign: float) -> torch.Tensor:
        return warper.fields((delta / max_shift).clamp(0, 1), divergence, sign)

    measured, expected = measure_disparity(color, make_fields, 60.0, 2.0)
    assert abs(measured - expected) <= 1.5


def test_vr180_depth_limit() -> None:
    from iw3.vr180.pipeline import FrameRenderer, RenderOptions

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    options = RenderOptions(settings=StereoSettings(), inpaint=False, supersample=1)
    renderer = FrameRenderer(options, device)
    color = make_plane_texture(256, 256, device)
    src_focal = 128 / math.tan(math.radians(60.0) / 2)
    # Apparent inverse distance = scene inverse distance
    mapping = ShotMapping(subject=1.0, gamma_subject=1.0, gamma_background=1.0, knee=0.5, scale=1.0, q_limit=10.0)

    def render(distance: float) -> None:
        invd = torch.full((64, 64), src_focal / distance, device=device)
        renderer.render(color, invd, mapping, src_focal, 60.0, 256, q_max=1.25 / distance)

    # Per-eye shift at 2 m is 3.5 px, within the limit of max_divergence 10 (12.8 px)
    render(2.0)
    assert renderer.depth_limit.limited_frames == 0 and renderer.depth_limit.message("x") is None
    # At 0.3 m it would be 23 px: flattened to the limit, which is at 0.545 m
    render(0.3)
    assert renderer.depth_limit.frames == 2 and renderer.depth_limit.limited_frames == 1
    assert renderer.depth_limit.distance is not None and abs(renderer.depth_limit.distance - 0.545) < 0.01
    assert renderer.depth_limit.message("x") is not None


def test_vr180_stereo_mapping() -> None:
    settings = StereoSettings()
    # Nearest content at 0.5 m is pushed back to the minimum distance
    mapping = make_shot_mapping(subject=1 / 2.0, nearest=1 / 0.5, magnification=1.0, settings=settings)
    p = torch.tensor([0.0, 1e-3, 1 / 10.0, 1 / 2.0, 1 / 0.5])
    q = mapping(p)
    assert float(q[0]) == 0.0
    assert bool((q >= 0).all())
    assert bool((q[1:] > q[:-1]).all())
    assert float(q[-1]) <= 1 / settings.min_distance + 1e-6
    # Orthostereo when the content is within the comfort range
    mapping = make_shot_mapping(subject=1 / 3.0, nearest=1 / 2.0, magnification=1.0, settings=settings)
    assert abs(float(mapping(torch.tensor([1 / 3.0]))[0]) - 1 / 3.0) < 1e-6
    assert isinstance(mapping, ShotMapping)


def test_vr180_hole_mask() -> None:
    # A foreground block shifted by 10 px leaves a 10 px hole on its right side in the right eye
    # and on its left side in the left eye. A 1 px strand is ignored.
    delta = torch.zeros((4, 100))
    delta[:, 40:60] = 10.0
    delta[:, 80] = 10.0
    right = hole_mask(delta, 1.0, HoleSettings())[0]
    left = hole_mask(delta, -1.0, HoleSettings())[0]
    expected_right = torch.zeros(100)
    expected_right[50:60] = 1
    expected_left = torch.zeros(100)
    expected_left[40:50] = 1
    assert torch.equal(right, expected_right)
    assert torch.equal(left, expected_left)


def test_vr180_hole_mask_depth_ramp() -> None:
    # A soft depth edge: delta ramps from 10 to 0 over 5 px. The ramp pixels land spread over the disocclusion,
    # 2.5 px apart; they would split it into gaps narrower than min_width. With stretch, the whole span is a hole
    delta = torch.zeros((4, 100))
    delta[:, :50] = 10.0
    delta[:, 50:55] = torch.tensor([8.0, 6.0, 4.0, 2.0, 0.0])
    ramp = hole_mask(delta, 1.0, HoleSettings())[0]
    assert ramp[42:54].sum() >= 10
    off = hole_mask(delta, 1.0, HoleSettings(stretch=100.0))[0]
    assert off.sum() == 0


# M2SVid (5 GB, large GPU) is covered by test_vr180_m2svid_tiles with a stand-in model
@pytest.mark.parametrize("model", [name for name in INPAINT_MODELS if name not in REFERENCE_MODELS])
@pytest.mark.parametrize("video", [False, True])
def test_vr180_inpaint_models(model: str, video: bool) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geom = RenderGeometry(src_h=128, src_w=128, fov_deg=60.0, eye_size=256, supersample=1, edge_feather=0.0)
    sg = get_sample_grid(geom, device)
    color = make_plane_texture(96, 160, device)
    hole = torch.zeros((1, 96, 160), device=device)
    hole[:, :, 70:90] = 1.0
    frame = EyePair(left=color, right=color, sg=sg, left_hole=hole, right_hole=hole)
    inpainter = EyeInpainter(device, video=video, holes=HoleSettings(), model=model)
    count = 14 if video else 1
    out = []
    for _ in range(count):
        out += inpainter.push(frame)
    out += inpainter.flush()
    assert len(out) == count
    for pair in out:
        for eye in (pair.left, pair.right):
            assert eye.shape == color.shape and torch.isfinite(eye).all()
            # Pixels far from the hole are kept, the hole is filled
            diff = (eye.float() - color).abs().mean(dim=0)
            assert float(diff[:, :40].max()) < 0.01 and float(diff[:, 120:].max()) < 0.01
            assert float(diff[:, 75:85].mean()) > 0.01


def test_vr180_inpaint_model_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    # A model with its own sequence length that takes shorter sequences gets no padding at the end
    import iw3.vr180.inpaint as inpaint

    lengths = []

    class FakeModel:
        needs_reference = True
        seq_len = 25
        variable_length = True

        def infer(self, x: torch.Tensor, mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
            assert reference.shape == x.shape
            lengths.append(x.shape[0])
            return x

    monkeypatch.setitem(inpaint.INPAINT_MODELS, "fake", lambda video, device_id: FakeModel())
    geom = RenderGeometry(src_h=64, src_w=64, fov_deg=60.0, eye_size=128, supersample=1, edge_feather=0.0)
    sg = get_sample_grid(geom, torch.device("cpu"))
    color = make_plane_texture(32, 48)
    hole = torch.zeros((1, 32, 48))
    hole[:, 8:24, 20:28] = 1.0
    frame = EyePair(left=color, right=color, sg=sg, left_hole=hole, right_hole=hole, center=color)
    inpainter = EyeInpainter(torch.device("cpu"), video=True, holes=HoleSettings(), model="fake")
    out = []
    for _ in range(30):
        out += inpainter.push(frame)
    out += inpainter.flush()
    assert len(out) == 30
    # 3 context frames + 22 frames (19 returned), then 6 kept + 8 frames at the end (11 returned); both eyes
    assert lengths == [25, 25, 14, 14]


def test_vr180_inpaint_max_pixels_default() -> None:
    from iw3.vr180.cli import build_options, create_parser

    def max_pixels(*argv: str) -> int | None:
        args = create_parser().parse_args(["-i", "in.mp4", "-o", "out", *argv])
        return build_options(args)[0].inpaint_max_pixels

    assert max_pixels() is None
    assert max_pixels("--inpaint-model", "m2svid") == 512 * 512
    assert max_pixels("--inpaint-model", "m2svid_no_full_attention", "--low-vram") == 512 * 512
    assert max_pixels("--low-vram") == 1280 * 800
    assert max_pixels("--inpaint-model", "m2svid", "--inpaint-max-pixels", "1000000") == 1000000


def test_vr180_m2svid_tiles() -> None:
    from iw3.vr180.m2svid import M2SVidInpainter

    calls = []

    def fake_model(left: torch.Tensor, warped: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Stand-in for M2SVidModel: returns the left view, slightly brighter
        assert left.shape[-2:] == (128, 128) and warped.shape == left.shape and mask.shape[1] == 1
        # Holes are black in the warped view; the mask is dilated by 3 px beyond them
        inner = -F.max_pool2d(-mask, 3, stride=1, padding=1) > 0.5
        assert not bool(warped[inner.expand_as(warped)].any())
        calls.append(left.shape[0])
        return (left + 0.05).clamp(0, 1)

    inpainter = M2SVidInpainter(fake_model, tile_size=128, overlap=32)  # type: ignore[arg-type]
    eye = make_plane_texture(200, 300)
    reference = torch.roll(eye, shifts=-6, dims=-1)
    mask = torch.zeros((3, 1, 200, 300))
    # In the overlap of the first two tile columns (x 0-128 and 96-224)
    mask[:, :, 20:60, 100:110] = 1.0
    out = inpainter.infer(eye.expand(3, -1, -1, -1), mask, reference.expand(3, -1, -1, -1))
    assert out.shape == (3, 3, 200, 300) and torch.isfinite(out).all()
    # Only tiles with holes are generated, all frames at once
    assert len(calls) == 2 and calls == [3, 3]
    diff = (out - eye).abs().mean(dim=1)
    assert float(diff[:, 120:, :].max()) == 0.0 and float(diff[:, :, 150:].max()) == 0.0
    assert float(diff[:, 30:50, 102:108].mean()) > 0.01


def test_vr180_matte_layer() -> None:
    from iw3.vr180.layers import MatteLayerSettings, composite, forward_warp, matte_layer

    H, W = 128, 256
    # Subject on the left with a soft edge over x 120-136; shift 8 px on the subject (x < 136), 1 px behind it
    x = torch.arange(W, dtype=torch.float32)
    matte = ((136 - x) / 16).clamp(0, 1).expand(H, W)
    color = torch.stack([torch.full((H, W), 0.9), torch.full((H, W), 0.1), torch.full((H, W), 0.1)])
    background = torch.tensor([0.1, 0.1, 0.9]).view(3, 1, 1)
    color = color * matte + background * (1 - matte)
    delta = torch.where(torch.arange(64) < 34, 8.0, 1.0).expand(32, 64)
    # The defaults are for full-size frames; this one is 256 px wide
    layer, delta_fg = matte_layer(color, delta, matte, MatteLayerSettings(depth_radius=64))
    assert layer.shape == (4, H, W) and delta_fg.shape == (H, W)
    # The layer covers the soft edge, not the inside of the subject or the background
    assert float(layer[3, :, 40].max()) == 0.0 and float(layer[3, :, 200].max()) == 0.0
    assert float(layer[3, :, 128].min()) > 0.3
    # Its color is close to the subject's (the narrowed matte mixes in a little background), its shift the subject's
    fg = layer[:3, :, 128] / layer[3, :, 128]
    assert float((fg - torch.tensor([0.9, 0.1, 0.1]).view(3, 1)).abs().max()) < 0.2
    assert abs(float(delta_fg[:, 128].mean()) - 8.0) < 0.5
    # Forward warp: content moves by -sign * delta
    dot = torch.zeros((4, 1, 32))
    dot[:, 0, 10] = 1.0
    moved = forward_warp(dot, torch.full((1, 32), 3.0), 1.0)
    assert float(moved[3, 0, 7]) == 1.0
    out = composite(torch.zeros((3, 1, 32)), moved)
    assert float(out[0, 0, 7]) == 1.0 and float(out[0, 0, 10]) == 0.0


def test_vr180_depth_stabilizer() -> None:
    from iw3.vr180.stabilize import DepthStabilizer

    # A static picture with a depth estimate that jitters from frame to frame: the jitter is reduced
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stabilizer = DepthStabilizer(device)
    color = make_plane_texture(128, 128, device)
    g = torch.Generator(device="cpu").manual_seed(0)
    raw, out = [], []
    for _ in range(12):
        invd = 1.0 + 0.05 * torch.randn((64, 64), generator=g)
        raw.append(invd)
        out.append(stabilizer(color, invd.to(device)).cpu())
    raw_jitter = torch.stack(raw[6:]).std(dim=0).mean()
    out_jitter = torch.stack(out[6:]).std(dim=0).mean()
    assert float(out_jitter) < 0.6 * float(raw_jitter)
    # After a reset, the estimate is returned as it is
    stabilizer.reset()
    assert torch.equal(stabilizer(color, raw[0].to(device)).cpu(), raw[0])


def test_vr180_surround_projection_round_trip() -> None:
    from iw3.vr180.surround import panorama_to_view, rotation, view_to_panorama

    g = torch.Generator().manual_seed(0)
    pano = F.interpolate(torch.rand((1, 3, 32, 32), generator=g), size=(512, 512), mode="bicubic")[0].clamp(0, 1)
    rot = rotation(30.0, -20.0, torch.device("cpu"))
    view = panorama_to_view(pano, rot, 256, 256, 128.0)
    back, valid = view_to_panorama(view, rot, 128.0, 512)
    inner = valid.bool() & (F.max_pool2d(1 - valid[None], 9, stride=1, padding=4)[0] == 0)
    assert float(inner.float().mean()) > 0.05
    assert float((back - pano).abs()[inner.expand_as(back)].mean()) < 0.02


def test_vr180_surround_disparity() -> None:
    # A sphere at 2 m around the viewer: at the center, the eyes see it with the disparity of a real point at 2 m
    from iw3.vr180.surround import render_surround_eye

    E, S, distance, ipd = 512, 512, 2.0, 0.063
    g = torch.Generator().manual_seed(0)
    pano = F.interpolate(torch.rand((1, 3, 64, 64), generator=g), size=(S, S), mode="bicubic")[0].clamp(0, 1)
    alpha = torch.ones((1, S, S))
    q = torch.full((1, S, S), 1.0 / distance)
    left = render_surround_eye(pano, alpha, q, -1.0, ipd, E, supersample=2)
    right = render_surround_eye(pano, alpha, q, 1.0, ipd, E, supersample=2)
    expected = 2 * math.atan(ipd * 0.5 / distance) * E / math.pi
    row, col, half = E // 2, E // 2 + round(expected / 2), 12
    patch = left[:, row - half : row + half, col - half : col + half]
    costs = []
    for s in range(0, 2 * math.ceil(expected) + 1):
        candidate = right[:, row - half : row + half, col - s - half : col - s + half]
        costs.append(float(((patch - candidate) ** 2).mean()))
    measured = min(range(len(costs)), key=lambda i: costs[i])
    assert abs(measured - expected) <= 1.0


def test_vr180_surround_tracking() -> None:
    from iw3.vr180.surround import TrackingReference, push_pull_fill, translate

    g = torch.Generator().manual_seed(0)
    plate = F.interpolate(torch.rand((1, 3, 48, 48), generator=g), size=(384, 384), mode="bicubic")[0].clamp(0, 1)
    ref = TrackingReference(plate, size=384)
    dx, dy, gain = ref.measure(translate(plate, 3.0, -2.0) * 1.1)
    assert abs(dx - 3.0) < 0.5 and abs(dy + 2.0) < 0.5
    assert bool(((gain - 1.1).abs() < 0.05).all())
    hole = torch.zeros((1, 384, 384))
    hole[:, 100:200, 120:260] = 1
    filled = push_pull_fill(plate, hole)
    assert not bool(torch.isnan(filled).any())
    assert torch.equal(filled[:, :50], plate[:, :50])


def test_vr180_surround_canvas_and_panorama_front() -> None:
    from iw3.vr180.surround import erp360_canvas, panorama_front

    g = torch.Generator().manual_seed(0)
    plate = F.interpolate(torch.rand((1, 3, 16, 16), generator=g), size=(256, 256), mode="bicubic")[0].clamp(0, 1)
    canvas = erp360_canvas(plate, 60.0, 1024)
    assert tuple(canvas.shape) == (3, 512, 1024)
    assert torch.equal(canvas[:, 5, 5], torch.tensor([0.0, 1.0, 0.0]))
    # The center of the canvas is the center of the plate
    assert float((canvas[:, 256, 512] - plate[:, 128, 128]).abs().max()) < 0.05
    # A 60 degree frame covers 1/6 of the 360 degree width
    covered = (canvas[1] < 0.999) | (canvas[0] > 0.001)
    width = int(covered[256].sum())
    assert abs(width - 1024 / 6) < 4

    front = F.interpolate(torch.rand((1, 3, 32, 32), generator=g), size=(256, 256), mode="bicubic")[0].clamp(0, 1)
    pano360 = torch.zeros((3, 256, 512))
    pano360[:, :, 128:384] = front
    assert float((panorama_front(pano360, 256) - front).abs().mean()) < 0.01


def make_smooth_texture(H: int, W: int, device: torch.device | str = "cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    color = F.interpolate(torch.rand((1, 3, H // 64 + 2, W // 64 + 2), generator=g), size=(H, W), mode="bicubic")[0]
    return (0.25 + 0.5 * color).clamp(0, 1).to(device)


def zero_fill_model(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Stand-in for LaMa: lama_fill then continues the surroundings smoothly into the hole
    return torch.zeros_like(image)


def test_vr180_plate_samples() -> None:
    from iw3.vr180.plate import PlateSamples, PlateSettings

    samples = PlateSamples(6, PlateSettings(max_frames=4, size=32))
    taken = []
    for index in range(100):
        if samples.wants(index):
            samples.add(index, torch.rand((3, 48, 64)), torch.rand((12, 16)))
            taken.append(index)
    assert taken[:3] == [0, 6, 12]
    # Full at 2 * max_frames: every other sample is dropped and the interval doubles
    assert samples.interval > 6 and len(samples.colors) < 8 and len(samples.colors) == len(samples.depths)
    assert samples.colors[0].shape == (3, 24, 32) and samples.colors[0].dtype == torch.uint8
    assert samples.source_size == (48, 64)


def test_vr180_background_plate() -> None:
    from iw3.vr180.plate import PlateSamples, PlateSettings, build_plate, seen_background

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = PlateSettings()
    H = W = 256
    ramp = torch.linspace(0, 0.1, W).expand(H, W)
    background = torch.stack([0.2 + ramp, 0.4 + ramp, 0.6 - ramp])
    subject, far = 2.0, 0.5
    samples = PlateSamples(1, settings)
    for i in range(16):
        x = background.clone()
        invd = torch.full((64, 64), far)
        # A block that stays, and a bar that crosses the picture
        x[:, 96:160, 96:160] = torch.tensor([0.8, 0.0, 0.0]).view(3, 1, 1)
        invd[24:40, 24:40] = subject
        c = 14 * i // 4 * 4
        x[:, :, c : c + 40] = torch.tensor([0.0, 0.8, 0.0]).view(3, 1, 1)
        invd[:, c // 4 : c // 4 + 10] = subject
        samples.add(i, x.to(device), invd.to(device))
    seen = seen_background(samples, device, settings)
    assert seen is not None and seen.source_size == (H, W)
    plate = build_plate(seen, subject, device, settings, zero_fill_model)
    assert plate is not None and len(plate.layers) == 2
    first, cleared = plate.layers
    assert first.color.shape == (3, H, W) and cleared.color.shape == (3, H, W)
    block = torch.zeros((64, 64), dtype=torch.bool)
    block[22:42, 22:42] = True
    block_p = F.interpolate(block.float()[None, None], size=(H, W), mode="nearest")[0, 0] > 0.5
    # The seen layer has the background where the bar passed, and the block
    diff = (first.color.float().cpu() - background).abs().amax(dim=0)
    assert float(diff[~block_p].max()) < 0.02
    assert float((first.invd.cpu()[~block] - far).abs().max()) < 1e-3
    assert float(first.valid.cpu()[~block].min()) == 1.0
    assert float((first.invd.cpu()[26:38, 26:38] - subject).abs().max()) < 1e-3
    assert float(first.color.float().cpu()[0, 104:152, 104:152].min()) > 0.7
    # The cleared layer has the background behind the block: color and depth continued from around it
    diff = (cleared.color.float().cpu() - background).abs().amax(dim=0)
    assert float(diff[~block_p].max()) < 0.02
    assert float(diff.max()) < 0.1
    assert float((cleared.invd.cpu() - far).abs().max()) < 1e-2
    assert float(cleared.valid.cpu().min()) == 1.0

    # No background behind the subject: no plate
    samples = PlateSamples(1, settings)
    for i in range(16):
        samples.add(i, background.to(device), torch.full((64, 64), subject, device=device))
    seen = seen_background(samples, device, settings)
    assert seen is not None and build_plate(seen, subject, device, settings, zero_fill_model) is None


def test_vr180_plate_hole_side() -> None:
    from iw3.vr180.plate import background_side, lighting_gain, side_error

    inf = float("inf")
    value = torch.arange(12, dtype=torch.float32).expand(2, 12).clone()
    hole = torch.zeros((2, 12), dtype=torch.bool)
    hole[:, 5:8] = True
    # Left eye: the background is left of the hole. Smallest of the 3 pixels before it
    left = background_side(value, hole, -1.0)
    assert left[0, 5:8].tolist() == [2.0, 2.0, 2.0]
    # Right eye: right of the hole
    right = background_side(value, hole, 1.0)
    assert right[0, 5:8].tolist() == [8.0, 8.0, 8.0]
    # A hole at the side of the picture has no background side
    hole[:] = False
    hole[:, :3] = True
    assert background_side(value, hole, -1.0)[0, :3].tolist() == [inf, inf, inf]

    frame = torch.linspace(0.2, 0.6, 24).expand(3, 2, 24).clone()
    hole = torch.zeros((2, 24), dtype=torch.bool)
    hole[:, 10:16] = True
    # The plate has what the frame has beside the hole
    error = side_error(frame, frame.clone(), hole, -1.0, reach=4, skip=2)
    assert float(error[:, 10:16].max()) < 1e-6
    # ... or something else
    other = frame.clone()
    other[:, :, :10] += 0.3
    error = side_error(frame, other, hole, -1.0, reach=4, skip=2)
    assert float((error[:, 10:16] - 0.3).abs().max()) < 1e-5
    # The right eye looks at the other side
    error = side_error(frame, other, hole, 1.0, reach=4, skip=2)
    assert float(error[:, 10:16].max()) < 1e-6
    hole[:, :10] = True
    assert bool(side_error(frame, other, hole, -1.0, reach=4, skip=2)[:, :16].isinf().all())

    # The frame is 15% brighter than the plate where both show the same; the factor is continued into the rest
    plate = make_smooth_texture(64, 64)
    weight = torch.ones((1, 64, 64))
    weight[:, 20:40, 20:40] = 0
    frame = plate * 1.15
    frame[:, 20:40, 20:40] = 1.0
    gain = lighting_gain(frame, plate, weight, 1.25)
    assert float((gain - 1.15).abs().max()) < 0.02
    assert float(lighting_gain(plate * 2, plate, weight, 1.25).max()) <= 1.25


def test_vr180_align_background() -> None:
    from iw3.vr180.plate import align_background

    def texture(seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        x = F.interpolate(torch.rand((1, 3, 24, 24), generator=g), size=(256, 256), mode="bicubic")[0]
        return (0.25 + 0.5 * x).clamp(0, 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = texture(1)
    background = torch.ones((64, 64), dtype=torch.bool)
    background[16:48, 24:40] = False
    # The same view, a little off and brighter
    picture = torch.roll(reference, shifts=(4, -6), dims=(1, 2)) * 1.3
    aligned, error = align_background(picture.clamp(0, 1), reference, background, device)
    assert error < 0.02
    inner = (slice(None), slice(16, 240), slice(16, 240))
    assert float((aligned.cpu() - reference)[inner].abs().mean()) < 0.03
    # Another view
    _, error = align_background(texture(7), reference, background, device)
    assert error > 0.04


def test_vr180_plate_fill() -> None:
    from iw3.vr180.pipeline import FrameRenderer, RenderOptions
    from iw3.vr180.plate import BackgroundPlate, PlateLayer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    options = RenderOptions(settings=StereoSettings(), inpaint=True, supersample=1, stabilize_depth=False)
    H = W = 512
    src_focal = (W / 2) / math.tan(math.radians(60.0) / 2)
    mapping = ShotMapping(subject=1.0, gamma_subject=1.0, gamma_background=1.0, knee=0.5, scale=1.0, q_limit=10.0)
    near, far = 0.6, 5.0
    background = make_smooth_texture(H, W, device)
    color = background.clone()
    color[:, 128:384, 192:320] = torch.tensor([0.9, 0.1, 0.1], device=device).view(3, 1, 1)
    invd = torch.full((128, 128), src_focal / far, device=device)
    invd[32:96, 48:80] = src_focal / near
    invd_far = torch.full((128, 128), src_focal / far, device=device)

    def render(x: torch.Tensor, d: torch.Tensor, plate: BackgroundPlate | None) -> EyePair:
        renderer = FrameRenderer(options, device)
        return renderer.render(x, d, mapping, src_focal, 60.0, 512, q_max=1.25 / near, plate=plate)

    def layer(x: torch.Tensor) -> BackgroundPlate:
        return BackgroundPlate([PlateLayer(color=x, invd=invd_far.clone(), valid=torch.ones_like(invd_far))])

    truth = render(background, invd_far, None)
    plain = render(color, invd, None)
    filled = render(color, invd, layer(background))
    for side in ("left", "right"):
        hole = getattr(plain, f"{side}_hole")
        assert hole is not None and float(hole.mean()) > 0.005
        mask = hole[0] > 0.5
        # The holes are filled with the background, nothing is left to inpaint
        left_over = getattr(filled, f"{side}_hole")
        assert float(left_over[0][mask].mean()) < 0.05
        error = (getattr(filled, side).float() - getattr(truth, side).float()).abs().amax(dim=0)
        before = (getattr(plain, side).float() - getattr(truth, side).float()).abs().amax(dim=0)
        assert float(error[mask].mean()) < 0.03 < float(before[mask].mean())
        # ... and the rest of the picture is the frame's
        away = F.max_pool2d(hole[None], 31, stride=1, padding=15)[0, 0] < 0.5
        assert float((getattr(filled, side).float() - getattr(plain, side).float()).abs()[:, away].max()) < 1e-3

    # The plate is used in another lighting, and takes on the frame's
    dark = render(color, invd, layer(background * 0.87))
    for side in ("left", "right"):
        mask = getattr(plain, f"{side}_hole")[0] > 0.5
        assert float(getattr(dark, f"{side}_hole")[0][mask].mean()) < 0.05
        error = (getattr(dark, side).float() - getattr(truth, side).float()).abs().amax(dim=0)
        assert float(error[mask].mean()) < 0.03

    # A plate that does not have what the frame shows beside the holes is not used
    other = render(color, invd, layer(1 - background))
    for side in ("left", "right"):
        assert torch.equal(getattr(other, f"{side}_hole"), getattr(plain, f"{side}_hole"))
        assert torch.allclose(getattr(other, side).float(), getattr(plain, side).float(), atol=1e-4)


def test_vr180_pitch() -> None:
    from iw3.vr180.render import RenderGeometry, get_sample_grid
    from iw3.vr180.surround import erp360_canvas

    # The center of the picture is shown `pitch` degrees below eye level, straight ahead
    E = 360
    for pitch in (0.0, 40.0):
        geom = RenderGeometry(
            src_h=256, src_w=256, fov_deg=90.0, eye_size=E, supersample=1, edge_feather=0.01, pitch=pitch
        )
        sg = get_sample_grid(geom, torch.device("cpu"))
        i = int((sg.grid[0, ..., 0].abs() + sg.grid[0, ..., 1].abs()).argmin())
        row, col = divmod(i, sg.grid.shape[2])
        assert abs((sg.y0 + row + 0.5) / E * 180 - 90 - pitch) < 1.0
        assert abs((sg.x0 + col + 0.5) / E * 180 - 90) < 1.0

    plate = torch.zeros((3, 64, 64))
    plate[2, 28:36, 28:36] = 1.0
    canvas = erp360_canvas(plate, 90.0, 720, background=(0.0, 0.0, 0.0), pitch=40.0)
    ys, xs = torch.nonzero(canvas[2] > 0.5, as_tuple=True)
    assert abs(float(ys.float().mean() + 0.5) / 360 * 180 - 90 - 40.0) < 1.0
    assert abs(float(xs.float().mean() + 0.5) / 720 * 360 - 180) < 1.0

    # The canvas made at the camera's tilt, turned up by 30 degrees: the picture is 10 degrees below the horizon
    from iw3.vr180.surround import panorama_front

    front = panorama_front(canvas, 360, lift=30.0)
    ys, xs = torch.nonzero(front[2] > 0.5, as_tuple=True)
    assert abs(float(ys.float().mean() + 0.5) / 360 * 180 - 90 - 10.0) < 1.0

    # A picture 90 degrees wide and tall, from a camera that looks down by 70 degrees, is shown 45 degrees down
    from iw3.vr180.pipeline import RenderOptions, view_pitch

    options = RenderOptions(settings=StereoSettings())
    assert abs(view_pitch(70.0, 90.0, 100, 100, options) - 45.0) < 1e-6
    assert view_pitch(30.0, 90.0, 100, 100, options) == 30.0
    assert view_pitch(70.0, 90.0, 100, 100, replace(options, fit_pitch=False)) == 70.0


def test_vr180_auto_pitch() -> None:
    from iw3.vr180.tilt import BINS, camera_pitch, pitch_from_histogram

    # A floor 1 m below the camera and a wall 3 m ahead, seen by a camera that looks down by `pitch`
    def scene(pitch: float, wall: bool) -> torch.Tensor:
        h = w = 256
        f = 0.6 * w
        c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        y = (torch.arange(h, dtype=torch.float32) + 0.5 - h / 2).view(h, 1).expand(h, w) / f
        floor = c * y + s  # inverse depth along the optical axis
        invd = floor.clamp(min=1e-3)
        if wall:
            invd = torch.maximum(invd, ((c - s * y) / 3).clamp(min=1e-3))
        return invd

    for pitch, wall in ((0.0, True), (20.0, True), (45.0, False), (70.0, False)):
        estimate = camera_pitch(scene(pitch, wall), 0.6)
        assert estimate is not None and abs(estimate - pitch) < 3.0, (pitch, estimate)
    # Nothing horizontal in view
    assert pitch_from_histogram(torch.zeros(BINS)) is None


def test_vr180_eye_alpha() -> None:
    from iw3.vr180.render import RenderGeometry, eye_alpha, get_sample_grid

    # Each eye samples the picture shifted sideways: the window is transparent where that is beyond its edge
    geom = RenderGeometry(src_h=256, src_w=256, fov_deg=90.0, eye_size=256, supersample=1, edge_feather=0.01)
    sg = get_sample_grid(geom, torch.device("cpu"))
    off = torch.full((1, 1, 32, 32), 20 * 2 / 255)
    alpha = eye_alpha(torch.cat([off, torch.ones_like(off)], dim=1), geom)
    row = sg.alpha.shape[1] // 2
    left, right = slice(0, sg.alpha.shape[2] // 2), slice(sg.alpha.shape[2] // 2, None)
    # Sampling 20 px to the right: the right side is cut, the left one is not
    assert float(alpha[0, row, right].sum()) < float(sg.alpha[0, row, right].sum()) - 4
    assert torch.allclose(alpha[0, row, left], sg.alpha[0, row, left], atol=1e-4)


def test_vr180_strip_decision() -> None:
    from iw3.vr180.plate import PlateSettings, strip_decision, strip_labels

    hole = torch.zeros((16, 16), dtype=torch.bool)
    hole[2:14, 3:5] = True
    hole[2:14, 10:12] = True
    labels = strip_labels(hole)
    assert len(set(labels[hole].tolist())) == 2
    settings = PlateSettings()
    fits = hole.clone()
    fits[2:6, 3:5] = False  # a third of the first strip does not fit: the whole strip takes the plate
    fits[2:14, 10:12] = False
    fits[2:4, 10:12] = True  # most of the second does not: none of it does
    w = strip_decision(hole, hole, fits, None, settings)
    assert float(w[2:14, 3:5].min()) == 1.0 and float(w[2:14, 10:12].max()) == 0.0
    # A strip that had the plate keeps it while a third still fits, and leaves it gradually
    fits2 = hole.clone()
    fits2[2:10, 3:5] = False
    kept = strip_decision(hole, hole, fits2, w, settings)
    assert float(kept[2:14, 3:5].min()) == 1.0
    fits2[:, 3:5] = False
    fading = strip_decision(hole, hole, fits2, w, settings)
    assert abs(float(fading[2:14, 3:5].mean()) - (1 - settings.strip_fade)) < 1e-5


def test_vr180_side_shading() -> None:
    from iw3.vr180.plate import side_shading

    # The frame is in a shadow (0.5) the plate (0.8) does not have: the plate takes it on beside the hole and at the
    # hole's edge, less and less into the hole, on the side the hole's background is on
    frame, plate = torch.full((3, 6, 30), 0.5), torch.full((3, 6, 30), 0.8)
    hole = torch.zeros((6, 30), dtype=torch.bool)
    hole[:, 12:24] = True
    left = side_shading(frame, plate, hole, -1.0, 4, 2, 8, 6)[0, 3]
    assert abs(float(left[8]) - 0.51 / 0.81) < 1e-4 and float(left[12]) < float(left[16]) < 1.0
    assert float(left[2]) == 1.0 and float(left[26]) == 1.0
    right = side_shading(frame, plate, hole, 1.0, 4, 2, 8, 6)[0, 3]
    assert abs(float(right[26]) - 0.51 / 0.81) < 1e-4 and float(right[12]) == 1.0
