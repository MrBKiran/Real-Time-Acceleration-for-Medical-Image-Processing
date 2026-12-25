"""Tests for training the AI lump-finder on BUSI.

BUSI is a public set of breast ultrasound pictures, each with masks (answer sheets: the lump
painted white). These tests write a small fake copy of BUSI to disk, so no download is needed.
They cover the training side (``src/ai``), which happens before the pipeline is run and produces
the model that the pipeline uses.
Run from the project folder:  python -m pytest tests/test_busi_training.py

Words: *training* = showing the model pictures and their masks and adjusting it; *training /
validation / test set* = pictures to learn from / to choose the best version with / looked at once
at the end for an honest score; *Dice* = overlap score between guess and truth (1 = perfect);
*epoch* = one pass through the training pictures; *batch* = a handful processed together.
"""
import cv2
import numpy as np
import torch

from src.ai.data import BUSI
from src.ai.train import main, split_busi


# Helper (not a test): write the fake dataset, 3 folders of n noise pictures each. "benign" and
# "malignant" pictures get a round white mask; "normal" (no lump) pictures get none.
def _fake_busi(root, n=12):
    rng = np.random.default_rng(0)        # fixed starting value: the same fake pictures every run
    for cls in ("benign", "malignant", "normal"):
        (root / cls).mkdir(parents=True)
        for i in range(1, n + 1):
            img = (rng.random((300, 400)) * 120 + 40).astype(np.uint8)    # grey noise
            name = f"{cls} ({i})"
            cv2.imwrite(str(root / cls / f"{name}.png"), img)
            mask = np.zeros_like(img)     # all black = no lump
            if cls != "normal":
                cv2.circle(mask, (200, 150), 40, 255, -1)                 # paint a filled white disc
                cv2.imwrite(str(root / cls / f"{name}_mask.png"), mask)
                if i == 1:   # second lesion mask file, merged by the loader
                    m2 = np.zeros_like(img); cv2.circle(m2, (60, 60), 20, 255, -1)
                    cv2.imwrite(str(root / cls / f"{name}_mask_1.png"), m2)


# If this fails: the code that reads BUSI picks up the wrong files or hands the model pictures of the
# wrong size, so training on real pictures would be wrong or would crash.
# (tmp_path is a throwaway folder supplied by pytest, the tool that runs the tests.)
def test_busi_loader_layout_masks_and_shapes(tmp_path):
    _fake_busi(tmp_path)
    ds = BUSI(tmp_path)                   # the BUSI loader
    assert len(ds) == 36                                  # masks are not counted as images
    x, y = ds[0]                          # x = a picture, y = its mask
    # Each is 1 grey layer, 256 rows, 256 columns.
    assert x.shape == (1, 256, 256) and y.shape == (1, 256, 256)
    # The first picture has two mask files to merge: one disc in the middle, one near a corner.
    # (Positions are row, column after resizing to 256 x 256.)
    assert y[0, 128, 128] == 1 and y[0, 51, 38] == 1 and y.max() == 1      # both mask files merged
    normal = [i for i, it in enumerate(ds.items) if it[2] == "normal"][0]
    assert ds[normal][1].sum() == 0                        # normal images have empty masks
    # With augmentation (random flips, crops and brightness changes, for variety) the output is
    # 256 x 128, the size of the pipeline's pictures.
    aug = BUSI(tmp_path, augment=True)
    assert all(aug[i][0].shape == (1, 256, 128) for i in range(8))


# If this fails: a picture ends up in more than one of the three sets (scores would look dishonestly
# good), or training on mixed real and simulated data no longer runs and saves what it should.
def test_split_is_disjoint_and_train_all_runs(tmp_path):
    _fake_busi(tmp_path)
    splits = split_busi(tmp_path, 0.2, 0)     # 20% for validation; 0 = random seed
    names = [{p for p, _, _ in s.items} for s in splits]           # train, validation, test
    # No set is empty, and together they hold each of the 36 pictures exactly once.
    assert all(names) and sum(map(len, names)) == len(set.union(*names)) == 36      # no image in two sets
    # A very short real training run (1 epoch) on the fake BUSI mixed with a pool of 16 synthetic
    # (program-made) pictures.
    out = tmp_path / "m.pt"                   # .pt = checkpoint file: the saved model
    main(["--data", "all", "--busi-root", str(tmp_path), "--n", "16", "--epochs", "1",
          "--batch", "4", "--workers", "0", "--out", str(out)])
    # The saved file must record which data was used, validation scores for both kinds of data,
    # and test scores (all test pictures, and only those with a lump).
    ck = torch.load(out, weights_only=True)
    assert ck["data"] == "all" and "busi_dice" in ck["history"][0] and "synthetic_dice" in ck["history"][0]
    assert "all_dice" in ck["test"] and "with_lesion_dice" in ck["test"]


# If this fails: training the classifier (benign / malignant / normal) is broken, or its test pictures
# differ from the plain model's, so fine-tuning from a saved model would test on pictures it learned from.
def test_classify_head_training_and_inference(tmp_path):
    from src.ai.infer import LesionDetector
    _fake_busi(tmp_path)
    tr, va, te = split_busi(tmp_path, 0.2, 0, classify=True)
    assert set(va.labels()) == {0, 1, 2}                   # stratified: every class in validation
    names = lambda s: {p for p, _, _ in s.items}
    assert names(te) == names(split_busi(tmp_path, 0.2, 0)[2])             # same test set either way
    assert not names(te) & (names(tr) | names(va)) and not names(tr) & names(va)
    x, y, lab = tr[0]
    assert x.shape == (1, 256, 128) and lab.item() in (0, 1, 2)
    out = tmp_path / "c.pt"
    main(["--data", "all", "--busi-root", str(tmp_path), "--classify", "--n", "16", "--epochs", "1",
          "--batch", "4", "--workers", "0", "--out", str(out), "--init", "models/tinyunet.pt"])
    ck = torch.load(out, weights_only=True)
    assert ck["n_classes"] == 3 and "busi_acc" in ck["history"][0] and "all_balanced_acc" in ck["test"]
    det = LesionDetector(str(out), "cpu")
    prob, cls = det.segment_and_classify(torch.rand(256, 128))
    assert prob.shape == (256, 128) and set(cls) == {"benign", "malignant", "normal"}
    assert abs(sum(cls.values()) - 1) < 1e-5
