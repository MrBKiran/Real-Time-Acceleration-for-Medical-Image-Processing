"""Image-quality and timing metrics.

A "metric" is a number that measures how good something is. Three kinds are here: how clearly a lump
(lesion) shows in a picture, how well the AI's marking matches the truth, and how fast the pipeline is.
Where it sits: not a stage of the pipeline itself; the pipeline runner and the evaluation and benchmark
(speed test) scripts call it.

Words used here:
  * Pixel: one dot of the picture. Pictures here are NumPy arrays of shape (rows, columns).
  * Mask: a picture of the same shape that says True/1 for the pixels belonging to some region.
  * Latency: time from data in to picture out, for one frame (picture).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


# CNR (contrast-to-noise ratio): does a lump stand out from its surroundings?
# `inside` and `outside` are True/False masks choosing the pixels of the lump and around it.
# Result = difference of the two average brightnesses divided by how much the brightness jitters
# (square root of the two "variances" added). Higher is better. 1e-12 avoids dividing by zero.
def cnr(img, inside, outside):
    a, b = img[inside], img[outside]
    return float(abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var() + 1e-12))


def gcnr(img, inside, outside, bins=64):
    """Generalised CNR (Rodriguez-Molares 2020): 1 - histogram overlap, in [0,1].

    It asks how little the brightness values inside and outside the lump overlap:
    1 = no overlap (lump perfectly distinct), 0 = the two look the same.
    """
    # A histogram counts how many pixels fall into each of 64 brightness ranges ("bins").
    # Both histograms use the same ranges, from the darkest to the brightest pixel of the picture.
    lo, hi = float(img.min()), float(img.max())
    if hi <= lo:                          # a completely flat picture: nothing to tell apart
        return 0.0
    # density=True scales each histogram so that its total area is 1.
    ha, _ = np.histogram(img[inside], bins, (lo, hi), density=True)
    hb, _ = np.histogram(img[outside], bins, (lo, hi), density=True)
    w = (hi - lo) / bins                  # width of one bin
    # The shared area = the smaller of the two bars in each bin, times the bin width.
    return float(1 - np.minimum(ha, hb).sum() * w)


def speckle_snr(env, region):
    """mean/std of the linear envelope; ~1.91 for fully developed speckle.

    Envelope = the echo strength before log compression. Speckle = the grain of ultrasound
    ("fully developed": made by very many tiny reflectors). std = standard deviation, the size of
    the jitter. The value 1.91 does not apply to a picture after log compression.
    """
    # env: the picture; region: True/False mask of the pixels to measure.
    r = env[region]
    return float(r.mean() / (r.std() + 1e-12))


# Makes the "surroundings" used for CNR: a ring around a lump. "Dilation" grows a mask outwards, one
# pixel per iteration. Take the lump grown by width+3 pixels and remove the lump grown by 3 pixels:
# what is left is a ring `width` pixels thick, kept 3 pixels away from the lump's blurry edge.
def ring_mask(mask, width=6):
    from scipy.ndimage import binary_dilation
    m = mask.astype(bool)
    return binary_dilation(m, iterations=width + 3) & ~binary_dilation(m, iterations=3)


# Dice score: 2 x overlap / (size of guess + size of truth). 1 = perfect, 0 = no overlap.
# pred = the AI's mask, gt = "ground truth" (the correct mask). & means "in both".
# eps makes the score 1 (not 0 divided by 0) when both masks are empty.
def dice(pred, gt, eps=1e-7):
    p, g = pred.astype(bool), gt.astype(bool)
    return float((2 * (p & g).sum() + eps) / (p.sum() + g.sum() + eps))


# IoU ("intersection over union"): overlap divided by the total area covered by either mask
# (| means "in either"). A stricter cousin of Dice.
def iou(pred, gt, eps=1e-7):
    p, g = pred.astype(bool), gt.astype(bool)
    return float(((p & g).sum() + eps) / ((p | g).sum() + eps))


# Collects the time each pipeline stage takes, frame after frame, and summarises it.
# (@dataclass writes the object's set-up code for us.)
@dataclass
class LatencyStats:
    # stage name -> list of measured times in seconds. Each object gets its own, initially empty.
    samples: dict = field(default_factory=dict)

    # Record one measurement for the stage called `name`.
    def add(self, name, seconds):
        self.samples.setdefault(name, []).append(seconds)

    # One set of statistics per stage.
    def summary(self, warmup=2):
        out = {}
        for k, v in self.samples.items():
            # The first `warmup` frames are often slower while things start up, so leave them out (only
            # if there are enough measurements). x 1e3 turns seconds into milliseconds (ms).
            a = np.asarray(v[warmup:] if len(v) > warmup + 2 else v) * 1e3
            # mean = average; p50 = half the frames were at least this fast; p95 = 95 of 100 were at
            # least this fast (shows the slow cases); max = slowest; n = number of measurements.
            out[k] = dict(mean_ms=float(a.mean()), p50_ms=float(np.percentile(a, 50)),
                          p95_ms=float(np.percentile(a, 95)), max_ms=float(a.max()), n=int(a.size))
        return out


# A stopwatch, used as  "with Timer() as t: ..."  and afterwards t.dt is the time taken in seconds.
# sync: a GPU (graphics processor) works in the background, so to time it correctly we must first wait
# for it to finish. `sync` is the function that does that waiting.
class Timer:
    def __init__(self, sync=None):
        self.sync = sync

    # Runs when the "with" block starts.
    def __enter__(self):
        if self.sync:
            self.sync()
        self.t = time.perf_counter()
        return self

    # Runs when the "with" block ends.
    def __exit__(self, *a):
        if self.sync:
            self.sync()
        self.dt = time.perf_counter() - self.t
