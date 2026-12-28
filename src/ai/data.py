"""Datasets for the segmentation model: synthetic phantoms and (optionally) BUSI.

These are the examples the AI learns from: pairs of (ultrasound picture, answer mask).
Where it sits: only used to train and check the model (``train.py``); the live pipeline never calls it.

Two sources:
  * SyntheticLesions - fake pictures made by a program, so the correct answer is known exactly.
  * BUSI - a public set of real breast ultrasound pictures with the lumps (lesions) marked.

Words used here:
  * Mask: the answer sheet, a picture that is 1 (white) on lump pixels and 0 (black) elsewhere.
  * Segmentation: deciding for every pixel whether it belongs to a lump.
  * Dataset: PyTorch's name for an object that hands out example number i when asked.
  * Augmentation: flipping and brightening training pictures to create variety.
  * Tensor: an array of numbers that can live on the GPU. Each picture and each mask is handed out as a
    tensor of shape (1, H, W): 1 grey channel, H rows (depth), W columns.
"""
from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.ai.normalize import normalize_bmode
from src.simulation.ultrasound import fast_bmode_phantom, layered_phantom


class SyntheticLesions(Dataset):
    """Infinite-ish stream of labelled speckle phantoms (deterministic per index).

    Phantom = a fake test object. Speckle = the grainy texture of ultrasound. Labelled = each picture
    comes with its mask. Deterministic per index = example number i is always the same picture.
    """

    # n = how many examples; shape = (rows, columns), the pipeline's picture size; seed = starting point
    # of the random numbers (a different seed gives different pictures); augment = allow random
    # mirroring; enhance_prob = share of pictures that are cleaned by the enhancement filters (0.7 = 70%);
    # return_label = also hand out a class label (only needed when training the classifier);
    # style = which fake pictures: "speckle" (plain), "layered" (more like the real recordings) or "mix".
    def __init__(self, n=2000, shape=(256, 128), seed=0, augment=True, enhance_prob=0.7, return_label=False,
                 style="speckle"):
        self.style = style
        # The deployed pipeline feeds the model *enhanced* frames, so most training
        # frames go through the same enhancement chain (train/inference match).
        # ("Inference" = using the trained model on a new picture. A "frame" is one picture.)
        self.n, self.shape, self.seed, self.augment, self.enhance_prob = n, shape, seed, augment, enhance_prob
        self._enh = None          # the enhancement filters are only created when first needed
        self.return_label = return_label      # label -1 = "no class" (ignored by the classification loss)

    # PyTorch asks this to find out how many examples there are.
    def __len__(self):
        return self.n

    # PyTorch asks this for example number i. Returns (picture, mask).
    def __getitem__(self, i):
        # A private random generator for this example number, so example i does not change from one
        # run (or epoch = one pass through the training pictures) to the next.
        rng = np.random.default_rng(self.seed * 1_000_003 + i)
        # Make a fake B-mode (grey ultrasound) picture with 0, 1 or 2 lumps (the 3 is not included).
        # img and mask are both (256, 128) arrays. The third result, the "envelope" (echo strength
        # before it is turned into grey levels), is not needed here.
        if self.style == "layered" or (self.style == "mix" and rng.random() < 0.5):
            img, mask, _ = layered_phantom(*self.shape, rng=rng)
        else:
            img, mask, _ = fast_bmode_phantom(*self.shape, n_lesions=int(rng.integers(0, 3)), rng=rng)
        # Most of the time, clean the picture with the same filters as the real pipeline.
        if rng.random() < self.enhance_prob:
            if self._enh is None:
                from src.enhancement.filters import Enhancer
                self._enh = Enhancer()
            img = self._enh(torch.from_numpy(img)).numpy().astype(np.float32)
        # Level the overall brightness, exactly as is done before the model is used (see normalize.py).
        img = normalize_bmode(img)
        # Augmentation: half of the examples are mirrored left-right, picture and mask together so they
        # still match. .copy() is needed because PyTorch cannot read a mirrored "view" of an array.
        # (The choice comes from rng above, so example i is mirrored either every time or never.)
        if self.augment and rng.random() < 0.5:
            img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
        # [None] adds the channel axis: (H, W) -> (1, H, W). Both are 32-bit decimal numbers.
        out = (torch.from_numpy(img)[None], torch.from_numpy(mask.astype(np.float32))[None])
        # -1 = a made-up picture with no benign/malignant class, so the classifier skips it.
        return out + (torch.tensor(-1),) if self.return_label else out


class BUSI(Dataset):
    """Breast Ultrasound Images (Al-Dhabyani 2020) - ``Dataset_BUSI_with_GT``.

    Layout: <root>/{benign,malignant,normal}/<name>.png with masks <name>_mask.png
    (extra lesions: <name>_mask_1.png ...; merged).  'normal' images get empty masks.
    Images are resized to ``shape`` (default 256x256; the model is fully
    convolutional, so it can also run on the pipeline's 256x128 frames).

    augment=True: random horizontal flip, 256x128 output (random crop or squeezed
    whole image - the pipeline's frame size), mild gamma/brightness jitter.

    "Fully convolutional" means the model only slides small windows, so the picture size is free.
    benign = harmless lump, malignant = cancerous lump, normal = no lump.
    """

    CLASSES = ("benign", "malignant", "normal")

    # root = the dataset folder; shape = (rows, columns) to resize to; crop_w = output width when
    # augmenting; indices = which pictures to keep (used to make the train/validation/test parts);
    # return_label = also hand out the class number; crop_prob = how often to cut a strip out.
    def __init__(self, root, shape=(256, 256), classes=CLASSES,
                 augment=False, crop_w=128, indices=None, return_label=False, crop_prob=0.7):
        self.shape, self.augment, self.crop_w = shape, augment, crop_w
        self.return_label, self.crop_prob = return_label, crop_prob
        self.classes = tuple(classes)
        # Build a list with one entry per picture: (picture file, its mask files, folder name).
        items = []
        for cls in classes:
            # sorted() gives the same order every time, so the split into parts can be repeated.
            for p in sorted((Path(root) / cls).glob("*.png")):
                # Mask files are answers, not pictures, so they are not listed as pictures.
                if "_mask" in p.name:
                    continue
                # Find this picture's mask files. glob.escape stops special characters in the file
                # name from being read as a search pattern.
                masks = sorted(p.parent.glob(glob.escape(p.stem) + "_mask*.png"))
                items.append((p, masks, cls))
        # Stop with a clear message if the folder is wrong.
        if not items:
            raise FileNotFoundError(f"no BUSI images under {root} (expected benign/malignant/normal sub-folders)")
        self.items = items if indices is None else [items[i] for i in indices]

    def __len__(self):
        return len(self.items)

    # Load picture number i from disk and prepare it. Returns (picture, mask).
    def __getitem__(self, i):
        p, masks, cls = self.items[i]
        h, w = self.shape
        # Read as grey (0..255) and resize. OpenCV (cv2, an image library) wants sizes as
        # (width, height), the reverse of the usual (rows, columns). INTER_AREA averages pixels.
        img = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0              # 0..255 -> 0..1
        # Build the answer mask: start all black, then add every mask file (a picture may have several
        # lumps). INTER_NEAREST copies the nearest pixel, so no in-between greys appear. "> 127" means
        # "this pixel is white", and np.maximum combines the masks.
        m = np.zeros((h, w), np.float32)
        for mp in masks:
            mm = cv2.resize(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST)
            m = np.maximum(m, (mm > 127).astype(np.float32))
        # Augmentation, for training pictures only.
        if self.augment:
            # A fresh random generator with no fixed seed: unlike the synthetic pictures, the same BUSI
            # picture is changed differently each time it is used.
            rng = np.random.default_rng()
            # Half the time, mirror left-right (picture and mask together).
            if rng.random() < 0.5:
                img, m = img[:, ::-1], m[:, ::-1]
            # Half the time, zoom in or out around a random point, so the model also learns small
            # lumps. Space opened up at the edges is filled by mirroring the picture.
            if rng.random() < 0.5:
                zoom = cv2.getRotationMatrix2D((float(rng.uniform(0, w)), float(rng.uniform(0, h))),
                                               0.0, float(rng.uniform(0.5, 1.2)))
                img, m = (cv2.warpAffine(np.ascontiguousarray(x), zoom, (w, h), flags=how,
                                         borderMode=cv2.BORDER_REFLECT_101)
                          for x, how in ((img, cv2.INTER_LINEAR), (m, cv2.INTER_NEAREST)))
            # The pipeline's pictures are narrower (128 columns) than these (256), so make them 128 wide.
            # All examples in a batch must have the same shape, or they cannot be stacked together.
            if self.crop_w and w > self.crop_w:               # always output (h, crop_w) so batches collate
                # Usually (crop_prob): cut out a random strip 128 columns wide (it may miss the lump).
                if rng.random() < self.crop_prob:
                    x0 = int(rng.integers(0, w - self.crop_w + 1))
                    img, m = img[:, x0:x0 + self.crop_w], m[:, x0:x0 + self.crop_w]
                else:                                           # whole image squeezed to the pipeline aspect
                    img = cv2.resize(np.ascontiguousarray(img), (self.crop_w, h), interpolation=cv2.INTER_AREA)
                    # Squeezing creates in-between values in the mask; "> 0.5" makes it 0 or 1 again.
                    m = (cv2.resize(np.ascontiguousarray(m), (self.crop_w, h), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
            # Jitter: raising to a power ("gamma") lightens or darkens the middle greys, adding a small
            # number shifts the brightness. clip keeps the result within 0..1.
            img = np.clip(img ** rng.uniform(0.8, 1.25) + rng.uniform(-0.08, 0.08), 0, 1)
        # Same per-frame brightness levelling as at inference (see normalize.py).
        # np.ascontiguousarray makes a tidy copy in memory, which PyTorch needs after mirroring.
        img = normalize_bmode(np.ascontiguousarray(img, dtype=np.float32))
        # (H, W) -> (1, H, W). With the default settings W is 128 when augmenting and 256 otherwise.
        out = (torch.from_numpy(img)[None], torch.from_numpy(np.ascontiguousarray(m))[None])
        return out + (torch.tensor(self.classes.index(cls)),) if self.return_label else out

    # The class number of every picture, in order (0 benign, 1 malignant, 2 normal).
    def labels(self):
        return [self.classes.index(c) for _, _, c in self.items]
