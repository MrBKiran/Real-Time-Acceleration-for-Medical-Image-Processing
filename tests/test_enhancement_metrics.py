"""Tests for the picture-cleaning filters (enhancement) and the quality scores (metrics).

Enhancement is the pipeline step between beamforming and the AI: it reduces *speckle*, the grainy
texture of ultrasound. Metrics are numbers that say how good a picture or a guess is.
Run from the project folder:  python -m pytest tests/test_enhancement_metrics.py

Words: *median / Wiener / bilateral* = three smoothing filters; *CLAHE* = contrast boost done in
small tiles; *torch* (PyTorch) version = the fast one that can use the GPU (graphics processor);
*CPU reference* = a trusted version from standard libraries, run on the ordinary processor;
a *mask* marks which pixels are lesion (lump).
"""
import numpy as np
import torch

from src.enhancement import filters as F
from src.metrics import cnr, dice, gcnr, ring_mask
from src.simulation.ultrasound import fast_bmode_phantom, layered_phantom


# Helper (not a test): a small fake ultrasound picture (128 rows x 96 columns, grey values 0 to 1)
# with one lesion, and the mask saying where the lesion is.
def _img():
    rng = np.random.default_rng(1)        # fixed starting value: the same picture every run
    img, mask, env = fast_bmode_phantom(128, 96, n_lesions=1, rng=rng)
    return img, mask.astype(bool)


# If this fails: the fake pictures the AI learns from are broken (wrong size, or no usable lump).
def test_layered_phantom_has_a_visible_lump():
    for seed in range(5):
        img, mask, _ = layered_phantom(n_lesions=1, rng=np.random.default_rng(seed))
        assert img.shape == mask.shape == (256, 128)
        assert 0.0 <= img.min() and img.max() <= 1.0 and 0 < mask.sum() < mask.size // 4
    assert layered_phantom(n_lesions=0, rng=np.random.default_rng(0))[1].sum() == 0


# If this fails: the fast filters used in the pipeline no longer do what the trusted versions do.
def test_torch_filters_match_cpu_references():
    img, _ = _img()
    t = torch.from_numpy(img)             # a tensor: PyTorch's kind of array
    # Median must match almost exactly. For Wiener and bilateral only the average difference has
    # to be small.
    assert np.allclose(F.median_t(t, 3).numpy(), F.median_cpu(img, 3), atol=1e-6)
    assert np.abs(F.wiener_t(t, 5).numpy() - F.wiener_cpu(img, 5)).mean() < 0.02
    assert np.abs(F.bilateral_t(t, 5, 2.0, 0.1).numpy() - F.bilateral_cpu(img, 5, 2.0, 0.1)).mean() < 0.03


# If this fails: a filter does not actually reduce grain, or produces grey levels outside 0 to 1.
def test_speckle_filters_reduce_variance_and_keep_range():
    assert torch.isfinite(F.wiener_t(torch.zeros(16, 16))).all()     # a flat picture must not give NaN
    img, mask = _img()
    bg = ~mask                            # background: every pixel that is not lesion
    t = torch.from_numpy(img)
    for f in (F.median_t, F.wiener_t, F.bilateral_t):
        out = f(t).numpy()
        assert out.min() >= -1e-5 and out.max() <= 1 + 1e-5
        # std (standard deviation) = how much the brightness jitters; it must go down.
        assert out[bg].std() < img[bg].std()


# If this fails: the filter chain (Enhancer) crashes on, or changes the kind of, a NumPy or torch array.
def test_enhancer_chain_runs_on_numpy_and_torch():
    img, _ = _img()
    e = F.Enhancer(["median", "bilateral", "clahe"])
    assert e(img).shape == img.shape and isinstance(e(img), np.ndarray)
    assert isinstance(e(torch.from_numpy(img)), torch.Tensor)


# If this fails: the quality scores are computed wrongly, so reported results could not be trusted.
def test_metrics_basic():
    a = np.zeros((20, 20)); a[:, :10] = 1            # picture: left half 1, right half 0
    ins, out = np.zeros_like(a, bool), np.zeros_like(a, bool)
    ins[:, :10], out[:, 10:] = True, True            # two regions: left half and right half
    # gCNR: how little two regions' brightness values overlap; 1 = not at all.
    assert gcnr(a, ins, out) == 1.0
    # Dice: overlap score of two regions; 1 = identical, about 0 = no overlap.
    assert dice(ins, ins) == 1.0 and dice(ins, out) < 0.01
    assert ring_mask(ins, 2).sum() > 0               # the band around a region is not empty
    # CNR (contrast-to-noise ratio): difference of average brightness divided by the jitter.
    # Below, two lots of random noise whose averages differ by 5: the top 25 rows come from the
    # brighter one. (In the np.where condition, the part before "if False" is never used.)
    rng = np.random.default_rng(0)
    n = rng.normal(0, 1, (50, 50)); n2 = n + 5
    assert cnr(np.where(ins[:, :1].repeat(50, 1)[:50, :50] if False else np.arange(50)[:, None] < 25, n2, n),
               np.arange(50)[:, None].repeat(50, 1) < 25, np.arange(50)[:, None].repeat(50, 1) >= 25) > 3
