"""Temporal depth stabilization along the picture's motion.

The depth model's output wobbles from frame to frame at object edges (hair especially), which shows as shimmering
outlines in stereo. The previous stabilized depth is moved along the optical flow to the current frame (RAFT) and
blended with the new estimate, so the depth follows the picture's motion but not the estimate's jitter. Where the flow
is not consistent forward and backward (occlusions, new content), the new estimate is used.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class StabilizeSettings:
    # Weight of the new estimate where the flow is consistent (1 = no stabilization)
    rate: float = 0.3
    # Forward-backward flow error (depth-map pixels) above which the new estimate is used
    max_flow_error: float = 1.0


def _load_raft(device: torch.device) -> torch.nn.Module:
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    return raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()


class DepthStabilizer:
    def __init__(self, device: torch.device, settings: StabilizeSettings | None = None):
        self.settings = settings or StabilizeSettings()
        self.device = device
        self.raft = _load_raft(device)
        self.depth: torch.Tensor | None = None
        self.image: torch.Tensor | None = None

    def reset(self) -> None:
        self.depth = self.image = None

    def _image(self, color: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
        # RAFT needs sizes divisible by 8, at least 128, and input in [-1, 1]
        h, w = (-(-max(s, 128) // 8) * 8 for s in size)
        x = F.interpolate(color[None].float().to(self.device), size=(h, w), mode="area")
        return x.clamp(0, 1) * 2 - 1

    @torch.inference_mode()
    def __call__(self, color: torch.Tensor, invd: torch.Tensor) -> torch.Tensor:
        """color: (3, H, W) frame in [0, 1]; invd: (h, w) depth estimate of the frame. Frames in order.
        Returns the stabilized depth (h, w)."""
        image = self._image(color, tuple(invd.shape))
        if self.depth is None or self.image is None or self.depth.shape != invd.shape:
            self.depth, self.image = invd.float(), image
            return invd
        h, w = invd.shape
        ih, iw = image.shape[-2:]
        flow_bw = self.raft(image, self.image)[-1]  # current -> previous
        flow_fw = self.raft(self.image, image)[-1]  # previous -> current
        flow_bw = F.interpolate(flow_bw, size=(h, w), mode="bilinear", align_corners=False)
        flow_fw = F.interpolate(flow_fw, size=(h, w), mode="bilinear", align_corners=False)
        scale = torch.tensor([w / iw, h / ih], device=flow_bw.device).view(1, 2, 1, 1)
        flow_bw, flow_fw = flow_bw * scale, flow_fw * scale
        gy, gx = torch.meshgrid(
            torch.arange(h, device=flow_bw.device), torch.arange(w, device=flow_bw.device), indexing="ij"
        )
        grid = torch.stack(
            [(gx + flow_bw[0, 0]) / max(w - 1, 1) * 2 - 1, (gy + flow_bw[0, 1]) / max(h - 1, 1) * 2 - 1], dim=-1
        )[None]
        previous = F.grid_sample(self.depth[None, None], grid, align_corners=True, padding_mode="border")[0, 0]
        back = F.grid_sample(flow_fw, grid, align_corners=True, padding_mode="border")
        consistent = ((flow_bw + back).norm(dim=1)[0] < self.settings.max_flow_error).float()
        rate = self.settings.rate * consistent + (1 - consistent)
        self.depth = torch.lerp(previous, invd.float().to(previous.device), rate)
        self.image = image
        return self.depth.to(invd.dtype).to(invd.device)
