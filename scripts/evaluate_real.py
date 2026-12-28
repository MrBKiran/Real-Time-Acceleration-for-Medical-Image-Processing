"""Check the pipeline on the REAL recordings (the Zenodo download), not the simulated ones.

    python -m scripts.evaluate_real

Needs the two files made by scripts/convert_zenodo_mat.py (see docs/PROJECT_GUIDE.md, "How to run").

1. Wire phantom (CIRS040GSE, a test block with a round fluid-like hole, a "cyst"): how clearly the
   cyst stands out, for 1 to 75 steering angles, before and after enhancement.
2. Lesion phantom (CIRS073): how often the AI reports a lump, per recording folder. The folder name
   says what was scanned (hypo_lesion = darker lump, hyper_lesion = brighter lump, no_lesion).
   "Was something reported" flatters the AI, so it also checks WHERE it points, against rough outlines
   in real_outlines.json. Those were drawn by eye by an AI assistant, not by an expert.
   lesion_examples.png shows the outlines (yellow) and the AI's marks (red).

CNR and gCNR: two scores for how different the inside of the cyst looks from the tissue around it
(higher is better; gCNR runs from 0 to 1).
"""
import argparse
import json
from pathlib import Path

import cv2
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


OUTLINES = Path(__file__).with_name("real_outlines.json")


def oval_mask(X, Z, outline):
    """True inside an outline [centre x, centre depth, half width, half height], given in mm."""
    cx, cz, rx, rz = outline
    return ((X * 1e3 - cx) / rx) ** 2 + ((Z * 1e3 - cz) / rz) ** 2 <= 1


def score_marks(prob, truth, min_area_px=40):
    """Judge one picture. prob = the AI's probabilities, truth = True on the lump (nowhere if none).

    A "mark" is a group of touching pixels the AI is more than half sure of, at least min_area_px big
    (smaller specks are ignored, as in the live detector). A mark counts as on the lump if at least
    half of it lies inside the outline. Returns (lump found, Dice overlap, number of false marks).
    "Found" also needs that mark to cover a tenth of the lump.
    """
    n, groups = cv2.connectedComponents((prob > 0.5).astype(np.uint8), connectivity=8)
    kept = np.zeros(truth.shape, bool)
    found, false = False, 0
    for i in range(1, n):          # group 0 is the background
        mark = groups == i
        if mark.sum() < min_area_px:
            continue
        kept |= mark
        inside = (mark & truth).sum()
        if inside < 0.5 * mark.sum():
            false += 1
        elif inside >= 0.1 * truth.sum():
            found = True
    both = kept.sum() + truth.sum()
    return found, (2 * (kept & truth).sum() / both if both else 1.0), false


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
    for ax, (folder, (img, prob, truth)) in zip(axes.ravel(), sorted(examples.items())):
        ax.imshow(img, cmap="gray", extent=extent)
        if truth is not None and truth.any():      # the outline drawn by eye
            ax.contour(truth, levels=[0.5], colors="yellow", extent=extent, origin="upper")
        if prob.max() > 0.5:
            ax.contour(prob, levels=[0.5], colors="red", extent=extent, origin="upper")
        ax.set_title(f"{folder} (surest: {prob.max():.2f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def lesion_detections(path, ckpt, device, out):
    d = load_npz(path)
    das, X, Z = make_das(d, device=device)
    enh, det = Enhancer(), LesionDetector(ckpt, device)
    folders, examples = {}, {}
    # The outlines go by position within a folder, so they only fit a file with the same pictures.
    labels = [str(x) for x in d["labels"]]
    outlines = json.loads(OUTLINES.read_text()) if OUTLINES.exists() else {}
    if any(name != "about" and labels.count(name) != len(o) for name, o in outlines.items()):
        print("real_outlines.json does not match this file (converted differently?): places not judged")
        outlines = {}
    lumps, clean = [], []       # (found, Dice, false marks) of outlined / lesion-free pictures
    for rf, label in zip(d["rf"], labels):
        _, img = picture(das, rf, enh)
        prob = det(img)
        found = len(det.detections(prob)) > 0
        f = folders.setdefault(label, [0, 0])   # [frames with a detection, frames]
        i = f[1]                                # position of this picture within its folder
        f[0] += found
        f[1] += 1
        p = prob.cpu().numpy()
        truth = None            # unknown (lump too faint to outline): not judged
        if outlines and label.startswith("no_"):
            truth = np.zeros(p.shape, bool)
            clean.append(score_marks(p, truth))
        elif label in outlines and outlines[label][i]:
            truth = oval_mask(X, Z, outlines[label][i])
            lumps.append(score_marks(p, truth))
        # Keep, per folder, the frame the model is surest about.
        if label not in examples or p.max() > examples[label][1].max():
            examples[label] = (img.cpu().numpy(), p, truth)
    draw_marks(examples, extent_mm(d), out / "lesion_examples.png")
    groups = {}
    for name, (hit, n) in folders.items():
        g = groups.setdefault(name.rstrip("0123456789"), [0, 0])
        g[0] += hit
        g[1] += n
    res = {"frames_with_detection": {k: f"{h}/{n}" for k, (h, n) in sorted(groups.items())},
           "per_folder": {k: f"{h}/{n}" for k, (h, n) in sorted(folders.items())}}
    if lumps:
        judged = lumps + clean
        res["judged_by_outline"] = {
            "lumps_found": f"{sum(f for f, _, _ in lumps)}/{len(lumps)}",
            "mean_dice_on_lumps": round(float(np.mean([s for _, s, _ in lumps])), 3),
            "false_marks_per_picture": round(sum(n for _, _, n in judged) / len(judged), 2),
            "lesion_free_pictures_left_clean": f"{sum(n == 0 for _, _, n in clean)}/{len(clean)}"}
    return res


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
