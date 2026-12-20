"""Camera tilt from the depth map: the normals of horizontal surfaces (floor, bed, table) point up.

Every surface the depth map shows has a normal. Horizontal ones point straight up in the world, so in the camera's
view their normal tells how far the camera looks down. Normals that point up in the picture are collected by the tilt
they stand for; the peaks are surfaces of one orientation. A wall facing the camera points up in the picture too, when
the camera looks up: it stands for 90 degrees more than the floor (see pitch_from_histogram).
"""

import torch
import torch.nn.functional as F

# Depth-map pixels the normals are computed at (long side)
NORMAL_SIZE = 128
# Normals turned sideways more than this (degrees) are not of a horizontal surface in a level picture
MAX_ROLL = 15.0
# A tilt is used when this fraction of the pixels shows surfaces of it
MIN_SHARE = 0.04
# Normals within this many degrees count as one surface orientation
WINDOW = 4.0
# Tilts steeper than this are taken for a wall ahead when that explains the surfaces about as well
MAX_FLOOR_PITCH = 80.0
# Bins of one degree over -180..180: a floor stands for the camera's tilt, a wall facing the camera for 90 more, a
# ceiling for 180 more
BINS = 360


def tilt_histogram(invd: torch.Tensor, focal: float) -> torch.Tensor:
    """invd: (h, w) inverse depth (any scale), focal: focal length / width. Returns the fraction of pixels whose
    surface is horizontal if the camera looks down by each angle (BINS bins over -180..180 degrees), on the CPU."""
    scale = max(invd.shape) / NORMAL_SIZE
    if scale > 1:
        invd = F.adaptive_avg_pool2d(
            invd[None, None].float(), (round(invd.shape[0] / scale), round(invd.shape[1] / scale))
        )[0, 0]
    invd = invd.float()
    h, w = invd.shape
    f = focal * w
    ys, xs = torch.meshgrid(
        torch.arange(h, device=invd.device) + 0.5 - h / 2,
        torch.arange(w, device=invd.device) + 0.5 - w / 2,
        indexing="ij",
    )
    z = invd.clamp(min=1e-6).reciprocal()
    points = torch.stack([xs / f * z, ys / f * z, z])
    dx = points[:, 1:-1, 2:] - points[:, 1:-1, :-2]
    dy = points[:, 2:, 1:-1] - points[:, :-2, 1:-1]
    n = torch.cross(dx, dy, dim=0)
    n = n / n.norm(dim=0, keepdim=True).clamp(min=1e-12)
    # Toward the camera
    n = torch.where((n * points[:, 1:-1, 1:-1]).sum(dim=0, keepdim=True) > 0, -n, n)
    nx, ny, nz = n.reshape(3, -1)
    # Sideways lean of the normal, and the tilt at which it points straight up
    roll = torch.rad2deg(torch.asin(nx.clamp(-1, 1)))
    pitch = torch.rad2deg(torch.atan2(-nz, -ny))
    level = roll.abs() < MAX_ROLL
    hist = torch.histc(pitch[level], bins=BINS, min=-180.0, max=180.0) / max(ny.numel(), 1)
    return hist.cpu()


def pitch_from_histogram(hist: torch.Tensor) -> float | None:
    """The camera's downward tilt in degrees from a tilt_histogram, or the mean of several. None: no horizontal
    surface in view.

    A surface whose normal stands for a tilt q is either horizontal (the camera looks down by q) or a wall facing the
    camera (the camera looks down by q - 90). The tilt is the one that most of the surfaces agree with; where the two
    readings are equally good, the surfaces are taken for horizontal ones."""
    hist = hist.float()
    width = 360.0 / BINS
    centers = torch.arange(BINS) * width - 180.0 + width / 2
    reach = round(WINDOW / width)
    padded = torch.cat([hist[-reach:], hist, hist[:reach]])
    full = F.avg_pool1d(padded[None, None], 2 * reach + 1, stride=1)[0, 0] * (2 * reach + 1)
    quarter = round(90.0 / width)
    # Tilts from -90 to 90 and the readings of floors, walls and ceilings for each
    tilt = torch.arange(quarter, 3 * quarter)
    floor = full[tilt]
    walls = full[(tilt + quarter) % BINS]
    ceiling = full[(tilt + 2 * quarter) % BINS]
    score = floor + walls + ceiling
    best = float(score.max())
    if best < MIN_SHARE:
        return None
    # Of the tilts that explain about as much, the one with the most floor; but a camera looking straight down at a
    # floor is less likely than one looking ahead at a wall
    near_best = score >= best * 0.95
    steep = centers[tilt] > MAX_FLOOR_PITCH
    if bool((near_best & ~steep).any()):
        near_best = near_best & ~steep
    k = int(torch.where(near_best, floor + 1e-3 * walls, torch.full_like(floor, -1.0)).argmax())
    # Refined on the readings of the kind that explains most
    offset = int(torch.stack([floor[k], walls[k], ceiling[k]]).argmax()) * quarter
    i = int(tilt[k]) + offset
    bins = torch.arange(i - reach, i + reach + 1) % BINS
    weight = hist[bins]
    ang = centers[int(tilt[k])] + (torch.arange(-reach, reach + 1).float() * width)
    if float(weight.sum()) <= 0:
        return float(centers[int(tilt[k])])
    # The readings near that bin, in terms of the tilt
    return float((weight * ang).sum() / weight.sum())


def camera_pitch(invd: torch.Tensor, focal: float) -> float | None:
    return pitch_from_histogram(tilt_histogram(invd, focal))
