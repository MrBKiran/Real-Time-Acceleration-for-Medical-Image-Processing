"""Check the pipeline on the REAL recordings (the Zenodo download), not the simulated ones.

    python -m scripts.evaluate_real

Needs the two files made by scripts/convert_zenodo_mat.py (see docs/PROJECT_GUIDE.md, "How to run").

1. Wire phantom (CIRS040GSE, a test block with a round fluid-like hole, a "cyst"): how clearly the
   cyst stands out, for 1 to 75 steering angles, before and after enhancement.
2. Lesion phantom (CIRS073): how often the AI reports a lump, per recording folder. The folder name
   says what was scanned (hypo_lesion = darker lump, hyper_lesion = brighter lump, no_lesion).
   This only checks "was something reported", not "in the right place": there are no hand-drawn
   answer masks for these recordings. Look at lesion_examples.png to judge the places by eye.

CNR and gCNR: two scores for how different the inside of the cyst looks from the tissue around it
(higher is better; gCNR runs from 0 to 1).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # draw into files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.common import load_npz, make_das, pick_angles
from src.ai.infer import LesionDetector
from src.enhancement.filters import Enhancer
from src.metrics import cnr, gcnr
from src.signal.torch_ops import log_compress
from src.visualization import show_panels

# Where the cyst is in the wire-phantom picture, in metres: sideways, depth, radius.
# Picked BY EYE from the reconstructed picture, so the scores carry that uncertainty.
CYST_X, CYST_Z, CYST_R = 0.8e-3, 17.0e-3, 2.8e-3


def cyst_masks(X, Z):
    """Two areas to compare: well inside the cyst, and a ring of tissue around it."""
    r = np.hypot(X - CYST_X, Z - CYST_Z)
    inside = r < 0.8 * CYST_R
    ring = (r > 1.25 * CYST_R) & (r < 1.8 * CYST_R)
    assert inside.any() and ring.any() and not (inside & ring).any()
    return inside, ring


def picture(das, rf, enhancer):
    """One frame of recordings -> (beamformed picture, enhanced picture), values 0..1."""
    raw = log_compress(das.envelope(rf), 60.0)
    return raw, enhancer(raw)


def extent_mm(d):
    return (d["x_lim"][0] * 1e3, d["x_lim"][1] * 1e3, d["z_lim"][1] * 1e3, d["z_lim"][0] * 1e3)


def wire_quality(path, device, out):
    d = load_npz(path)
    n_all, enh, res, shown = len(d["angles"]), Enhancer(), {}, {}
    assert n_all >= 11, "convert the wire phantom with --n-angles 75"
    for n in (1, 3, 5, 11, n_all):
        # n angles spread evenly over the recorded ones (the straight-ahead one if n == 1)
        sel = np.round(np.linspace(0, n_all - 1, n)).astype(int) if n > 1 else [n_all // 2]
        das, X, Z = make_das(pick_angles(d, sel), device=device)
        inside, ring = cyst_masks(X, Z)
        # Only the first recording: the cyst position above was picked on it, and the other recordings
        # show other parts of the block.
        raw, better = (p.cpu().numpy() for p in picture(das, d["rf"][0][sel], enh))
        res[n] = dict(cnr=round(cnr(raw, inside, ring), 3), gcnr=round(gcnr(raw, inside, ring), 3),
                      cnr_enhanced=round(cnr(better, inside, ring), 3),
                      gcnr_enhanced=round(gcnr(better, inside, ring), 3))
        shown[n] = (raw, better)
    show_panels([shown[1][0], shown[5][0], shown[n_all][0], shown[n_all][1]],
                ["1 angle", "5 angles", f"{n_all} angles", f"{n_all} angles, enhanced"],
                out / "wires_angles.png", extent=extent_mm(d), figsize_per=(3.6, 6.0))
    return res


def draw_marks(examples, extent, path):
    """One picture per folder with a red line round what the AI marks, so you can see WHERE it points.
    The counts alone cannot tell a mark on the lump from a mark in the wrong place."""
    cols = 4
    rows = (len(examples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 6.0 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (folder, (img, prob)) in zip(axes.ravel(), sorted(examples.items())):
        ax.imshow(img, cmap="gray", extent=extent)
        if prob.max() > 0.5:
            ax.contour(prob, levels=[0.5], colors="red", extent=extent, origin="upper")
        ax.set_title(f"{folder} (surest: {prob.max():.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def lesion_detections(path, ckpt, device, out):
    d = load_npz(path)
    das, _, _ = make_das(d, device=device)
    enh, det = Enhancer(), LesionDetector(ckpt, device)
    folders, examples = {}, {}
    for rf, label in zip(d["rf"], d["labels"]):
        _, img = picture(das, rf, enh)
        prob = det(img)
        found = len(det.detections(prob)) > 0
        f = folders.setdefault(str(label), [0, 0])   # [frames with a detection, frames]
        f[0] += found
        f[1] += 1
        p = prob.cpu().numpy()
        # Keep, per folder, the frame the model is surest about.
        if str(label) not in examples or p.max() > examples[str(label)][1].max():
            examples[str(label)] = (img.cpu().numpy(), p)
    draw_marks(examples, extent_mm(d), out / "lesion_examples.png")
    groups = {}
    for name, (hit, n) in folders.items():
        g = groups.setdefault(name.rstrip("0123456789"), [0, 0])
        g[0] += hit
        g[1] += n
    return {"frames_with_detection": {k: f"{h}/{n}" for k, (h, n) in sorted(groups.items())},
            "per_folder": {k: f"{h}/{n}" for k, (h, n) in sorted(folders.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wires", default="data/processed/zenodo_wires.npz")
    ap.add_argument("--lesions", default="data/processed/zenodo.npz")
    ap.add_argument("--ckpt", default="models/tinyunet.pt")
    ap.add_argument("--out", default="docs/results/real")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"cyst_quality_by_number_of_angles": wire_quality(a.wires, device, out),
           "lesion_phantom": lesion_detections(a.lesions, a.ckpt, device, out)}
    (out / "real_eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
