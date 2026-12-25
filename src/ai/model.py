"""Lightweight U-Net for lesion segmentation / detection on B-mode frames.

This is the AI network itself. Where it sits: beamforming -> enhancement -> THIS -> display.
``train.py`` teaches it, ``infer.py`` uses it.

Words used here (a lesion is a suspected lump; a frame is one picture):
  * B-mode: the familiar grey ultrasound picture.
  * Model / neural network: a function with many adjustable numbers (weights, or parameters).
  * Segmentation: deciding for every pixel (dot of the picture) whether it belongs to a lump.
  * CNN (convolutional neural network): a network that slides small windows over an image looking
    for patterns. That sliding-window step is called a "convolution".
  * U-Net: a CNN shaped like a U. The left side shrinks the image to understand the context, the
    right side grows it back to mark exact pixels.
  * Tensor: an array of numbers that can live on the GPU (graphics processor).

Tensor shapes are written (N, C, H, W): N = pictures handled together (the "batch"), C = "channels",
H = rows (depth), W = columns. A CNN channel is one layer in a stack of intermediate pictures.
It is NOT the same thing as a probe channel (the recording from one element of the probe).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# The basic building brick, used seven times below: "look for patterns, twice".
# i = number of channels going in, o = number of channels coming out. Height and width stay the same.
# Each of the two rounds does:
#   Conv2d      - convolution: a 3x3 window of weights slides over the picture. padding=1 adds a 1-pixel
#                 border so the size does not shrink. Each of the o output channels has its own weights.
#   BatchNorm2d - batch normalisation: rescales the numbers to a steady range, which helps training.
#                 It can add its own offset, so the convolution needs none (bias=False).
#   ReLU        - replaces negative numbers with 0. Without such a "bend" between them, several layers
#                 would be no more powerful than a single one. inplace=True saves memory.
def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )


class TinyUNet(nn.Module):
    """~120k parameters at base=8, ~480k at base=16 (the trained model in models/ uses 16).
    Both are small enough for real-time edge inference.

    "Parameters" are the weights. "Inference" means using the trained model on a new picture, and
    "edge" means on the device next to the patient rather than on a far-away server.

    base  = number of channels on the first level; each level further down has twice as many.
    in_ch = 1: one grey picture goes in. out_ch = 1: one "is this lump?" score per pixel comes out.
    """

    def __init__(self, base=8, in_ch=1, out_ch=1):
        super().__init__()
        b = base
        # Left side of the U (the "encoder"): three bricks with more and more channels (8, 16, 32).
        # The shrinking of the picture between them happens in forward() below.
        self.e1, self.e2, self.e3 = _block(in_ch, b), _block(b, 2 * b), _block(2 * b, 4 * b)
        # Bottom of the U (the "bottleneck"): smallest picture, most channels (64).
        self.bott = _block(4 * b, 8 * b)
        # Right side of the U (the "decoder"), three levels. Each level has two parts:
        #   u = ConvTranspose2d ("transposed convolution"): a learned way of doubling height and width,
        #       while halving the number of channels (the "2, 2" are window size and step).
        #   d = a brick that merges that result with the same-sized picture saved on the way down.
        #       The two are stacked first, which is why its input has twice as many channels.
        self.u3, self.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), _block(8 * b, 4 * b)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), _block(4 * b, 2 * b)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), _block(2 * b, b)
        # "Head": a 1x1 convolution that turns the 8 numbers of each pixel into one number, its score.
        self.head = nn.Conv2d(b, out_ch, 1)

    # forward() describes the journey of one batch of pictures through the network.
    # x: (N, 1, H, W) grey pictures. The shapes noted below are for the pipeline's H=256, W=128.
    def forward(self, x):
        # The picture gets halved three times (2 x 2 x 2 = 8), so both sides must divide by 8, otherwise
        # the two sides of the U would not fit together. "Padding" adds a mirrored ("reflect") border on
        # the right and bottom where needed; (0, pw, 0, ph) means left, right, top, bottom.
        H, W = x.shape[-2:]
        ph, pw = (-H) % 8, (-W) % 8                       # pad to multiple of 8
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        # Going down. "Max pooling" keeps the largest value of each 2x2 square, which halves height and
        # width, so the next brick sees a wider area of the original picture.
        e1 = self.e1(x)                                   # (N,  8, 256, 128)  fine detail
        e2 = self.e2(F.max_pool2d(e1, 2))                 # (N, 16, 128,  64)
        e3 = self.e3(F.max_pool2d(e2, 2))                 # (N, 32,  64,  32)
        b = self.bott(F.max_pool2d(e3, 2))                # (N, 64,  32,  16)  wide view, coarse positions
        # Going up. u doubles the size; torch.cat(..., 1) stacks the result with the saved picture of the
        # same size along the channel axis (a "skip connection": it brings back the sharp edges that
        # were lost while shrinking); d then merges the two.
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))      # stacked (N, 64,  64, 32) -> (N, 32,  64,  32)
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))     # stacked (N, 32, 128, 64) -> (N, 16, 128,  64)
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))     # stacked (N, 16, 256,128) -> (N,  8, 256, 128)
        # One score per pixel, (N, 1, H, W), with the padding cut off again. These raw scores are called
        # "logits": any number, larger = more likely lump. The callers turn them into probabilities
        # between 0 and 1 with torch.sigmoid; it is not done here.
        return self.head(d1)[..., :H, :W]


# Counts the adjustable numbers (weights) in a model, for printing. About 121,000 for TinyUNet.
def n_params(m):
    return sum(p.numel() for p in m.parameters())
