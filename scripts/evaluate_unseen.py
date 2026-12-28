"""Test the AI on a second test block (CIRS040GSE) that it was never designed around.

The better practice pictures (layered_phantom) were shaped by looking at the breast block (CIRS073),
so scores on that block flatter the model. This block played no part, so its score is the fairer one.
Its round targets were outlined by eye (by an AI assistant, not an expert) before any model was run
on it: phantom040_outlines.json.

First make the two input files (docs/PROJECT_GUIDE.md, "How to run"), then:
    python -m scripts.evaluate_unseen
    python -m scripts.evaluate_unseen --ckpt some_other_model.pt --out some_folder

Words: *dark hole* = a round fluid-filled target; *shaded disc* = a round target only a little brighter
or darker than what is around it (much harder); *false mark* = the AI marking where there is no target.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_real import draw_marks, extent_mm, load_npz, make_das, oval_mask, picture, score_marks
from src.ai.infer import LesionDetector
from src.enhancement.filters import Enhancer

OUTLINES = Path(__file__).with_name("phantom040_outlines.json")
KINDS = {"cyst": "dark_holes_found", "shade": "shaded_discs_found"}      # outline name -> result name


def judge_picture(prob, X, Z, outline):
    """Score one picture. Returns ({"cyst": [found?, ...], "shade": [...]}, false marks, truth mask).

    "ignore" targets count neither way: finding them earns nothing, marking them is not a false alarm.
    """
    masks = {kind: [oval_mask(X, Z, o) for o in outline.get(kind, [])] for kind in (*KINDS, "ignore")}
    nothing = np.zeros(prob.shape, bool)
    truth = np.logical_or.reduce([nothing, *masks["cyst"], *masks["shade"]])
    allowed = np.logical_or.reduce([truth, *masks["ignore"]])
    found = {kind: [score_marks(prob, m)[0] for m in masks[kind]] for kind in KINDS}
    return found, score_marks(prob, allowed)[2], truth


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/processed/zenodo_cirs040_low.npz",
                                                  "data/processed/zenodo_cirs040_high.npz"])
    ap.add_argument("--ckpt", default="models/tinyunet.pt")
    ap.add_argument("--out", default="docs/results/real")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enhancer, detector = Enhancer(), LesionDetector(a.ckpt, device)
    outlines = json.loads(OUTLINES.read_text())

    found, false_marks, examples = {kind: [] for kind in KINDS}, [], {}
    for path in a.data:
        d = load_npz(path)
        das, X, Z = make_das(d, device=device)
        folder = str(d["labels"][0])
        # The outlines go by position, so the file must hold exactly the pictures they were drawn on.
        assert set(map(str, d["labels"])) == {folder} and len(d["rf"]) == len(outlines[folder]), \
            f"{path} does not match the outlines"
        for i, (rf, outline) in enumerate(zip(d["rf"], outlines[folder])):
            _, img = picture(das, rf, enhancer)
            prob = detector(img).cpu().numpy()
            hits, wrong, truth = judge_picture(prob, X, Z, outline)
            for kind in KINDS:
                found[kind] += hits[kind]
            false_marks.append(wrong)
            if i % 5 == 0:          # every fifth picture for the figure: one per probe position
                examples[f"{folder} {i:02d}"] = (img.cpu().numpy(), prob, truth)

    res = {name: f"{sum(found[kind])}/{len(found[kind])}" for kind, name in KINDS.items()}
    res["false_marks_per_picture"] = round(sum(false_marks) / len(false_marks), 2)
    res["pictures_with_a_false_mark"] = f"{sum(n > 0 for n in false_marks)}/{len(false_marks)}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    draw_marks(examples, extent_mm(d), out / "unseen_examples.png")
    (out / "unseen_eval.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
