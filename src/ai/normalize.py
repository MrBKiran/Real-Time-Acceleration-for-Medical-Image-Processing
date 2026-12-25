"""Brightness levelling applied to every B-mode picture just before the AI looks at it.

Where it sits: beamforming -> enhancement -> THIS -> U-Net (the AI network). It is used both when
training (data.py) and when using the model (infer.py), so the model always gets pictures prepared
the same way.

B-mode = the familiar grey ultrasound picture; here each pixel is a number from 0 (black) to 1 (white).
"""
import numpy as np
import torch


def normalize_bmode(img, level=0.7):
    """Per-frame level normalisation: shift so the median grey level is ``level``.

    Makes the segmenter invariant to global gain / dynamic-range offsets (which differ
    between simulators, scanners and the choice of log-compression reference).
    Works on torch tensors and numpy arrays.

    In plain words: one machine (or setting) may give pictures that are brighter overall than another.
    Moving every picture to the same typical brightness stops that from confusing the model.
    ("Frame" = one picture. "Segmenter" = the model that marks the lumps.)
    """
    # Median = the middle value when all pixels are sorted, a "typical" grey of this picture.
    # Subtract it and add `level`, so the typical grey becomes about 0.7, then cut anything that falls
    # outside 0..1. The input is one picture (rows x columns) and the output has the same shape.
    # A tensor (PyTorch array, possibly on the GPU) and a NumPy array (ordinary array) need
    # different commands, hence the two cases.
    if isinstance(img, torch.Tensor):
        return (img - img.median() + level).clamp(0, 1)
    return np.clip(img - np.median(img) + level, 0, 1).astype(np.float32)
