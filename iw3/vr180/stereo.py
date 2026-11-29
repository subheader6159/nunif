"""Mapping from metric scene depth to apparent viewing distance.

Everything is done on inverse distances: p = 1/Z for the scene (Z from the depth model, in meters along the
optical axis) and q = 1/D for the apparent distance in the headset. q = 0 is optical infinity, which is also
zero disparity in 180-degree equirectangular output, so q >= 0 means the eyes never diverge.

Locally, the perceived depth-to-width ratio of an object (roundness) at scene depth Z is
    roundness = (d ln q / d ln p) / M
where M is the angular magnification of the display relative to the source camera.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

MIN_INVERSE_DEPTH = 1e-6


@dataclass(frozen=True)
class StereoSettings:
    ipd: float = 0.063
    # Apparent distance of the nearest content is kept at or beyond this (meters)
    min_distance: float = 0.3
    # Hard per-pixel limit, as a fraction of min_distance, for content the shot statistics missed
    hard_limit_ratio: float = 0.8
    # Multiplier on the stereo baseline (1 = orthostereo after magnification)
    strength: float = 1.0
    # Depth-to-width ratio of the subject relative to reality (1 = natural, > 1 exaggerates depth)
    roundness: float = 1.0
    # Exponent ratio for content behind the subject (< 1 flattens the background)
    bg_compress: float = 0.75
    # Upper limit of the baseline boost for shots without near content
    max_hyper: float = 2.0
    # Shots whose nearest content would appear farther than this get a baseline boost
    far_boost_distance: float = 4.0
    # Softness of the subject/background exponent transition in log inverse depth
    knee: float = 0.5
    min_gamma: float = 0.7
    max_gamma: float = 4.0


@dataclass(frozen=True)
class ShotMapping:
    subject: float  # subject inverse depth p_s (1/m)
    gamma_subject: float
    gamma_background: float
    knee: float
    scale: float  # baseline multiplier k
    q_limit: float  # hard limit of q (1/m)

    def unit(self, p: torch.Tensor) -> torch.Tensor:
        """Unit mapping h(p) with h(p_s) = p_s. Exponent gamma_subject for nearer content,
        gamma_background for farther content, blended with a softplus knee."""
        x = torch.log(p.clamp(min=MIN_INVERSE_DEPTH) / self.subject)
        g_s, g_b, tau = self.gamma_subject, self.gamma_background, self.knee
        y = g_b * x + (g_s - g_b) * tau * (F.softplus(x / tau) - math.log(2.0))
        return self.subject * torch.exp(y)

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        q = self.scale * self.unit(p)
        q = torch.where(p > MIN_INVERSE_DEPTH, q, torch.zeros_like(q))
        return q.clamp(max=self.q_limit)


def unit_scalar(p: float, subject: float, g_s: float, g_b: float, tau: float) -> float:
    x = math.log(max(p, MIN_INVERSE_DEPTH) / subject)
    softplus = math.log1p(math.exp(x / tau)) if x / tau < 30 else x / tau
    y = g_b * x + (g_s - g_b) * tau * (softplus - math.log(2.0))
    return subject * math.exp(y)


def make_shot_mapping(
    subject: float,
    nearest: float,
    magnification: float,
    settings: StereoSettings,
) -> ShotMapping:
    """subject, nearest: inverse depth (1/m) of the subject and of the nearest content in the shot."""
    subject = max(subject, MIN_INVERSE_DEPTH * 10)
    nearest = max(nearest, subject)
    g_s = min(max(magnification * settings.roundness, settings.min_gamma), settings.max_gamma)
    g_b = g_s * settings.bg_compress
    h_near = unit_scalar(nearest, subject, g_s, g_b, settings.knee)

    # Orthostereo at the subject, scaled by magnification: objects keep their real size and roundness
    scale = settings.strength * magnification
    boost_q = 1.0 / settings.far_boost_distance
    if scale * h_near < boost_q:
        scale = min(boost_q / h_near, scale * settings.max_hyper)
    comfort_q = 1.0 / settings.min_distance
    scale = min(scale, comfort_q / h_near)
    return ShotMapping(
        subject=subject,
        gamma_subject=g_s,
        gamma_background=g_b,
        knee=settings.knee,
        scale=scale,
        q_limit=1.0 / (settings.min_distance * settings.hard_limit_ratio),
    )


def disparity_pixels(q: torch.Tensor, focal: float, ipd: float) -> torch.Tensor:
    """Per-eye horizontal shift in source pixels for apparent inverse distance q."""
    return q * (focal * ipd * 0.5)
