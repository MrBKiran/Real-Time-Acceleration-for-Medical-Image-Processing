"""Dice/IoU of the AI stage against known lesion masks on the simulated *channel-data*
sequence (a different simulator from the one used to train the model).

    python -m scripts.evaluate_ai [--ckpt models/tinyunet.pt] [--out <results.json>]

In plain words: a report card for the AI. It is run by hand, outside the live pipeline. It takes a
recording made by a program (so the right answers are known), turns it into pictures the same way the
pipeline does, lets the model mark the lumps and compares the marks with the truth.

Words used here:
  * Channel data (RF data): the raw echo recordings, one per probe element. Not yet a picture.
  * Lesion: a suspected lump. Mask: picture that is 1 on lump pixels (dots), 0 elsewhere.
  * Segmentation: marking every pixel of a lump.
  * Dice score: 2 x overlap / (size of guess + size of truth); 1 = perfect, 0 = no overlap.
  * IoU: overlap divided by the total area covered by guess or truth; stricter than Dice.

It reads data/processed/sim_sequence.npz (made beforehand with scripts/simulate_dataset.py) and writes
docs/results/simulated/ai_on_simulated_channel_data.json.
"""
import argparse
import json

import numpy as np

from scripts.common import lesion_mask, load_npz, make_das
from src.ai.infer import LesionDetector
from src.enhancement.filters import Enhancer
from src.metrics import dice, iou
from src.signal.torch_ops import log_compress

# The three lumps of the simulated scene, in the same order as LESIONS in common.py.
# (Anechoic = gives no echo, black; hypoechoic = weak echo, dark; hyperechoic = strong echo, bright.)
LESION_NAMES = ("anechoic cyst", "hypoechoic", "hyperechoic")


# ckpt = the saved model to grade; data = the simulated recording. Returns the scores as a dictionary.
# (scripts/compare_models.py uses this too.)
def evaluate_cross_simulator(ckpt, data="data/processed/sim_sequence.npz", device="cpu"):
    # The recording: d["rf"] has shape (frames, angles, elements, samples). A frame is one picture's worth.
    d = load_npz(data)
    # Set up the beamformer (works out where each echo came from) for a grid of 128 columns x 256 rows.
    # X and Z are (256, 128) arrays: sideways position and depth of each pixel.
    das, X, Z = make_das(d, 128, 256, device)
    # det = the trained AI model; enh = the default cleaning filters (median + bilateral).
    det, enh = LesionDetector(ckpt, device), Enhancer()
    # Places to collect results: (Dice, IoU) pairs without and with cleaning, for each lump the share
    # of it that was found, and the number of separate lumps the AI reports in each frame.
    res = {"raw": [], "enhanced": []}
    per_lesion = {k: [] for k in LESION_NAMES}
    ndet = []
    for fi in range(len(d["rf"])):
        # As in the pipeline: beamform to get the echo strength ("envelope"), then take the logarithm
        # ("log compression") to get a grey B-mode picture, (256, 128) with values 0..1.
        b = log_compress(das.envelope(d["rf"][fi]))
        # The simulated lumps drift sideways by `step` metres every frame, so the true mask moves too.
        shift = float(d["step"]) * fi
        gt = lesion_mask(X, Z, shift)          # "ground truth": the correct mask, all lumps together
        e = enh(b)                             # the cleaned picture
        # Run the AI on both versions. A pixel counts as lump if its probability is above 0.5.
        for k, img in (("raw", b), ("enhanced", e)):
            p = det(img).cpu().numpy() > 0.5
            res[k].append((dice(p, gt), iou(p, gt)))
        # Then look at one lump at a time, on the cleaned picture.
        pe = det(e)
        p = pe.cpu().numpy() > 0.5
        for li, name in enumerate(LESION_NAMES):
            m = lesion_mask(X, Z, shift, [li]).astype(bool)
            per_lesion[name].append(float((p & m).sum() / m.sum()))     # fraction of lesion covered (recall)
        # Count the separate marked blobs.
        ndet.append(len(det.detections(pe)))
    # Average over all frames.
    out = {k: dict(dice=float(np.mean([a for a, _ in v])), iou=float(np.mean([b for _, b in v]))) for k, v in res.items()}
    out["lesion_recall_enhanced"] = {k: float(np.mean(v)) for k, v in per_lesion.items()}
    out["mean_detections_per_frame"] = float(np.mean(ndet))
    out["true_lesions_per_frame"] = 3
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/tinyunet.pt")
    ap.add_argument("--data", default="data/processed/sim_sequence.npz")
    ap.add_argument("--out", default="docs/results/simulated/ai_on_simulated_channel_data.json")
    a = ap.parse_args()
    out = evaluate_cross_simulator(a.ckpt, a.data)
    print(json.dumps(out, indent=1))
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
