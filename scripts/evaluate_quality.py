"""Before/after image-quality comparison of the enhancement filters on the simulated
sequence (ground-truth lesion masks known).

    python -m scripts.evaluate_quality

In plain words: does cleaning the picture help? Run by hand, outside the live pipeline. It tries several
combinations of filters on a recording made by a program and measures each result.

Words used here:
  * Enhancement filters: rules that clean the picture by combining neighbouring pixels (dots).
  * Lesion: a suspected lump. Ground-truth mask: a picture marking exactly where each lump really is.
  * Speckle: the grainy texture of ultrasound.
  * CNR: difference in average brightness between lump and surroundings, divided by the jitter.
  * gCNR: how little the brightness values of lump and surroundings overlap (0 to 1).
    For both, higher is better.

It reads data/processed/sim_sequence.npz and writes quality.json and enhancement_comparison.png into
docs/results/simulated.
"""
import json
from pathlib import Path

import numpy as np
import torch

from scripts.common import LESIONS, lesion_mask, load_npz, make_das
from src.enhancement.filters import Enhancer
from src.metrics import cnr, gcnr, ring_mask, speckle_snr
from src.signal.torch_ops import log_compress
from src.visualization import show_panels

# Load the recording (raw echo data, "RF") and set up the beamformer, which works out where each echo
# came from, for a grid of 128 columns x 256 rows. X, Z: position of each pixel in metres.
d = load_npz("data/processed/sim_sequence.npz")
das, X, Z = make_das(d, 128, 256, "cpu")
# The filter combinations ("chains") to compare. "none" = no cleaning, the starting point to beat.
chains = {"none": [], "median": ["median"], "wiener": ["wiener"], "bilateral": ["bilateral"],
          "median+bilateral": ["median", "bilateral"], "median+bilateral+clahe": ["median", "bilateral", "clahe"]}
n = len(d["rf"])                                      # number of frames (pictures) in the recording
# Empty places to collect the measurements of every frame, for every chain:
acc = {k: {l["name"]: [] for l in LESIONS} for k in chains}     # (CNR, gCNR) per lump
snr = {k: [] for k in chains}                                   # smoothness of the background
edge = {k: [] for k in chains}                                  # sharpness of one lump's edge
first = {}                                                      # first frame's picture, for the figure
for fi in range(n):
    # Echo strength (the "envelope"), then log compression to a grey B-mode picture, (256, 128), 0..1.
    env = das.envelope(d["rf"][fi])
    b = log_compress(env)
    # The lumps drift sideways a little every frame, so the true masks must move with them.
    shift = float(d["step"]) * fi
    bg = ~lesion_mask(X, Z, shift).astype(bool)       # background = every pixel outside all lumps
    for k, steps in chains.items():
        # Clean the picture with this chain (an empty list means: leave it as it is).
        out = Enhancer(steps)(b) if steps else b
        o = out.numpy()
        # For each lump, compare its inside with a ring of pixels around it.
        for li, l in enumerate(LESIONS):
            m = lesion_mask(X, Z, shift, [li]).astype(bool)
            acc[k][l["name"]].append((cnr(o, m, ring_mask(m, 6)), gcnr(o, m, ring_mask(m, 6))))
        # Background average divided by its jitter: higher means smoother.
        snr[k].append(speckle_snr(o, bg))   # on display (log) image: lower spread = smoother
        # edge sharpness: mean gradient magnitude on lesion boundary of the cyst
        # "Gradient" = how fast brightness changes from one pixel to the next. A higher value on the
        # border of the cyst (lump number 0) means a sharper edge.
        m0 = lesion_mask(X, Z, shift, [0]).astype(bool)
        gy, gx = np.gradient(o)                       # change downwards and change sideways
        g = np.hypot(gx, gy)                          # the two combined into one strength
        from scipy.ndimage import binary_dilation, binary_erosion
        # The border: lump grown by one pixel minus lump shrunk by one pixel.
        bnd = binary_dilation(m0, iterations=1) & ~binary_erosion(m0, iterations=1)
        edge[k].append(float(g[bnd].mean()))
        if fi == 0:
            first[k] = o
# Average every measurement over all frames.
res = {}
for k in chains:
    res[k] = {"cnr": {ln: float(np.mean([v[0] for v in vals])) for ln, vals in acc[k].items()},
              "gcnr": {ln: float(np.mean([v[1] for v in vals])) for ln, vals in acc[k].items()},
              "bg_mean_over_std": float(np.mean(snr[k])), "cyst_edge_gradient": float(np.mean(edge[k]))}
# Save the numbers, then print one line per chain.
Path("docs/results/simulated").mkdir(parents=True, exist_ok=True)
Path("docs/results/simulated/quality.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(f"{k:26s} CNR cyst {v['cnr']['anechoic cyst']:.2f} hypo {v['cnr']['hypoechoic']:.2f} hyper {v['cnr']['hyperechoic']:.2f} | "
          f"gCNR cyst {v['gcnr']['anechoic cyst']:.2f} | bg mean/std {v['bg_mean_over_std']:.2f} | edge {v['cyst_edge_gradient']:.3f}")
# Draw frame 0 after each chain, side by side. ext = picture edges in mm:
# sideways -12 to 12, depth from 5 (top) to 50 (bottom).
ext = (-12, 12, 50, 5)
ks = list(chains)
show_panels([first[k] for k in ks], ks, "docs/results/simulated/enhancement_comparison.png", extent=ext, figsize_per=(2.6, 4.6))
