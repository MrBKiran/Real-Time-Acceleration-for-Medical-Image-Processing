"""Speckle reduction / contrast enhancement - the open-source equivalents of
medfilt2, wiener2, imbilatfilt and adapthisteq.

Every filter takes and returns a float image in [0, 1].  ``*_t`` variants run on
torch tensors (GPU capable) and are what the real-time pipeline uses; the
``*_cpu`` variants use SciPy/OpenCV and serve as reference implementations.
(One exception: CLAHE has only a CPU version, which ``Enhancer`` uses when "clahe" is asked for.)

In plain words: this cleans up the ultrasound picture.
Where it sits: beamforming -> log compression -> THIS -> AI segmentation (marking lumps).

Words used here:
  * Speckle: the grainy texture of ultrasound, caused by echoes from countless tiny objects
    interfering with each other. It can hide faint lumps.
  * Filter: a rule that computes each new pixel (dot) from the pixels around it, its "window".
  * Contrast: how clearly darker and lighter parts differ.
  * Tensor: a PyTorch array that can live on the GPU (graphics processor), which does the same
    sum for many pixels at once. The CPU is the ordinary processor.

A picture has shape (H, W): H rows (depth) by W columns, 0 = black, 1 = white.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import wiener as _sp_wiener
from scipy.ndimage import median_filter

# ----------------------------- CPU reference ---------------------------------

# Median filter: replace each pixel with the middle value of its k x k neighbourhood. Removes specks
# but keeps edges. mode="nearest": beyond the border of the picture, repeat the edge pixel.
def median_cpu(img, k=3):
    return median_filter(img, size=k, mode="nearest")


# Wiener filter: smooths a lot where the area is flat, little where it changes (see wiener_t below for
# the idea step by step). SciPy's version treats pixels outside the picture as 0.
def wiener_cpu(img, k=5):
    return np.clip(_sp_wiener(img.astype(np.float64), (k, k)), 0, 1).astype(np.float32)


# Bilateral filter: average the neighbours that are both close AND similar in brightness, so that edges
# survive. sigma_s = how far "close" reaches (in pixels); sigma_r = how different in brightness still
# counts as "similar". (OpenCV wants them in the order: window size, sigma_r, sigma_s.)
def bilateral_cpu(img, k=5, sigma_s=2.0, sigma_r=0.1):
    return cv2.bilateralFilter(img.astype(np.float32), k, sigma_r, sigma_s)


# CLAHE ("contrast-limited adaptive histogram equalisation"): boosts contrast separately in small
# tiles (here a 4 x 4 grid). A histogram counts how many pixels have each grey level; equalisation
# spreads crowded levels apart. `clip` limits the boost, so grain is not blown up too much.
def clahe_cpu(img, clip=2.0, tiles=(4, 4)):
    # OpenCV's CLAHE works on whole numbers 0..255, so convert to those and back.
    u8 = np.clip(img * 255, 0, 255).astype(np.uint8)
    out = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(u8)
    return out.astype(np.float32) / 255.0

# ----------------------------- torch (GPU capable) ---------------------------

# Helper: for every pixel, copy out its k x k neighbourhood as one row, so that all pixels can be
# processed at the same time. PyTorch's image functions expect the shape (1, 1, H, W), where the two
# 1s mean "one picture" and "one grey channel".
def _windows(x, k):
    """(1,1,H,W) -> (H*W, k*k) sliding windows with edge-repeat ("replicate") padding."""
    p = k // 2                                   # how far a window reaches to each side (2 when k=5)
    # "Padding": add a border of repeated edge pixels, so edge pixels also have full windows.
    xp = F.pad(x, (p, p, p, p), mode="replicate")            # (1, 1, H+2p, W+2p)
    # unfold lists every window: (1, k*k, H*W). Drop the first axis and swap the other two.
    return F.unfold(xp, k).squeeze(0).T                      # (H*W, k*k)


# Median filter, tensor version. img: (H, W).
def median_t(img: torch.Tensor, k=3):
    H, W = img.shape
    # img[None, None] turns (H, W) into (1, 1, H, W). Take the middle value of each window row, giving
    # H*W numbers, then fold them back into a picture (H, W).
    return _windows(img[None, None], k).median(dim=1).values.view(H, W)


# Wiener filter, tensor version. It compares how much each area varies with the typical grain level.
def wiener_t(img: torch.Tensor, k=5):
    x = img[None, None]                                      # (1, 1, H, W)
    p = k // 2
    # Local mean: the average of each k x k window ("avg_pool2d" with step 1 keeps the picture size).
    mean = F.avg_pool2d(F.pad(x, (p,) * 4, mode="replicate"), k, 1)
    # Local variance (how much brightness jitters in the window) = average of the squares minus the
    # square of the average. clamp_min(0) removes tiny negative results caused by rounding.
    var = (F.avg_pool2d(F.pad(x * x, (p,) * 4, mode="replicate"), k, 1) - mean ** 2).clamp_min(0)
    # The noise level is estimated as the average of all the local variances.
    noise = var.mean()
    # New pixel = local mean + a share (0 to nearly 1) of the pixel's difference from that mean.
    # Flat area (variance below the noise level): share 0, fully smoothed.
    # Busy area (an edge): share near 1, detail kept.
    # (The last clamp avoids 0 / 0 on a perfectly flat picture.)
    out = mean + (var - noise).clamp_min(0) / var.clamp_min(noise).clamp_min(1e-12) * (x - mean)
    return out[0, 0].clamp(0, 1)                             # back to (H, W)


# Bilateral filter, tensor version. "Weight" here means how much a neighbour counts in an average
# (nothing to do with the weights of the AI model).
def bilateral_t(img: torch.Tensor, k=5, sigma_s=2.0, sigma_r=0.1):
    H, W = img.shape
    win = _windows(img[None, None], k)                         # (HW, k*k)
    # r = positions relative to the window centre (-2..2 when k=5); ys, xs = row and column offset of
    # each neighbour.
    r = (torch.arange(k, device=img.device) - k // 2).float()
    ys, xs = torch.meshgrid(r, r, indexing="ij")
    # ws, the "space" weight: a bell curve of distance, so near neighbours count more. (1, k*k)
    ws = torch.exp(-(ys ** 2 + xs ** 2) / (2 * sigma_s ** 2)).reshape(1, -1)
    center = img.reshape(-1, 1)                                # (HW, 1): the pixel being replaced
    # wr, the "range" weight: a bell curve of brightness difference, so similar neighbours count more.
    wr = torch.exp(-((win - center) ** 2) / (2 * sigma_r ** 2))  # (HW, k*k)
    w = ws * wr
    # Weighted average for every pixel: sum(weight x value) / sum(weights), folded back to (H, W).
    return ((w * win).sum(1) / w.sum(1)).view(H, W)

# ----------------------------- composite -------------------------------------

class Enhancer:
    """Configurable chain, e.g. ``Enhancer(["median", "bilateral", "clahe"])`` (default: median + bilateral).

    A "chain" means several filters applied one after another, each working on the previous result.
    """

    # Filter name -> tensor function. "clahe" is not listed here; __call__ handles it separately.
    STEPS_T = {"median": median_t, "wiener": wiener_t, "bilateral": bilateral_t}

    # steps = which filters, in which order. Extra settings per filter can be given by name, e.g.
    # Enhancer(bilateral={"sigma_r": 0.2}).
    def __init__(self, steps=("median", "bilateral"), **kw):
        self.steps = list(steps)
        self.kw = kw

    # Runs when the object is called like a function: cleaned = enhancer(picture).
    def __call__(self, img):
        # Accept a tensor or a NumPy (ordinary) array, and hand back the same kind.
        is_t = isinstance(img, torch.Tensor)
        x = img if is_t else torch.as_tensor(np.asarray(img, np.float32))
        for s in self.steps:
            if s == "clahe":
                # CLAHE runs on the CPU: copy the picture there, filter it, move it back.
                out = clahe_cpu(x.detach().cpu().numpy(), **self.kw.get("clahe", {}))
                x = torch.as_tensor(out, device=x.device)
            else:
                x = self.STEPS_T[s](x, **self.kw.get(s, {}))
        return x if is_t else x.cpu().numpy()
