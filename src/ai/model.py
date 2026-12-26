"""The AI networks: a small U-Net for marking lumps, and a small transformer to compare it with.

Where this sits: beamforming -> enhancement -> THIS -> display.
``train.py`` teaches a network, ``infer.py`` uses it.

Words used here (a lesion is a suspected lump; a frame is one picture):
  * B-mode: the familiar grey ultrasound picture.
  * Model / neural network: a function with many adjustable numbers (weights, or parameters).
  * Segmentation: deciding for every pixel (dot of the picture) whether it belongs to a lump.
  * Classification: one answer for the whole picture (benign, malignant or normal).
  * CNN (convolutional neural network): a network that slides small windows over an image looking
    for patterns. That sliding-window step is called a "convolution".
  * U-Net: a CNN shaped like a U. The left side shrinks the image to understand the context, the
    right side grows it back to mark exact pixels.
  * Transformer: a different design. It cuts the picture into small patches ("tokens") and lets every
    patch compare itself with every other patch ("attention").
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
    """~120k parameters at base=8, ~480k at base=16 (models/tinyunet.pt uses 16).
    Both are small enough for real-time edge inference.

    "Parameters" are the weights. "Inference" means using the trained model on a new picture, and
    "edge" means on the device next to the patient rather than on a far-away server.

    base  = number of channels on the first level; each level further down has twice as many.
    in_ch = 1: one grey picture goes in. out_ch = 1: one "is this lump?" score per pixel comes out.

    ``n_classes > 0`` adds a second, small output (a "classification head") that says what kind of
    picture it is (e.g. BUSI benign / malignant / normal), so one pass through the network gives both
    the lump mask and the class.  ``forward`` always returns only the mask scores, so the pipeline and
    the ONNX export work with either kind; ``forward_both`` returns (mask scores, class scores).
    """

    def __init__(self, base=8, in_ch=1, out_ch=1, n_classes=0):
        super().__init__()
        self.n_classes = n_classes
        b = base
        # Left side of the U (the "encoder"): three bricks with more and more channels (8, 16, 32).
        # The shrinking of the picture between them happens in _run() below.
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
        if n_classes:
            # The classification head: two layers of plain weighted sums ("Linear"). Its input is three
            # summaries of the bottleneck (see forward_both) plus the size of the marked area.
            # Dropout randomly silences 20% of the numbers during training, which discourages memorising.
            self.cls_head = nn.Sequential(nn.Linear(3 * 8 * b + 1, 32), nn.ReLU(inplace=True),
                                          nn.Dropout(0.2), nn.Linear(32, n_classes))

    # forward() describes the journey of one batch of pictures through the network.
    # x: (N, 1, H, W) grey pictures. Result: the mask scores only.
    def forward(self, x):
        return self._run(x)[0]

    def forward_both(self, x):
        seg, b = self._run(x)
        if not self.n_classes:
            raise RuntimeError("model has no classification head (n_classes=0)")
        # The class depends mostly on what is inside the lump, and on its size and shape. So the head is
        # told where the network itself thinks the lump is (m), shrunk to the bottleneck's size.
        # detach(): learning the class must not move the mask.
        H, W = x.shape[-2:]
        m = torch.sigmoid(F.pad(seg, (0, b.shape[-1] * 8 - W, 0, b.shape[-2] * 8 - H))).detach()
        m = F.avg_pool2d(m, 8)
        area = m.mean((-2, -1))                                           # (N, 1) share of the picture marked
        masked = (b * m).sum((-2, -1)) / (m.sum((-2, -1)) + 1e-3)         # average inside the lump
        # Join: average over the whole picture, average inside the lump, strongest value, and the area.
        feats = torch.cat([b.mean((-2, -1)), masked, b.amax((-2, -1)), area], 1)
        return seg, self.cls_head(feats)

    # The shared body: returns (mask scores, bottleneck). The shapes noted are for H=256, W=128, base=8.
    def _run(self, x):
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
        return self.head(d1)[..., :H, :W], b


# Counts the adjustable numbers (weights) in a model, for printing. About 121,000 for TinyUNet at base=8.
def n_params(m):
    return sum(p.numel() for p in m.parameters())


class _PosConv(nn.Module):
    """Tells the transformer where each patch is, using a small 3x3 convolution over the patch grid
    ("positional encoding"). It works for any picture size."""

    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

    def forward(self, t, hw):
        n, L, c = t.shape                                  # pictures, patches, numbers per patch
        g = t.transpose(1, 2).reshape(n, c, *hw)           # the list of patches back into a grid
        return t + self.dw(g).flatten(2).transpose(1, 2)


class TinySegFormer(nn.Module):
    """Small transformer that marks lumps, for comparing with the U-Net (CNN). Masks only.

    Three parts: a short convolution "stem" that shrinks the picture 4 times; ``depth`` transformer
    blocks working on patches at 1/8 of the size (256x128 in -> 32x16 = 512 patches); and a light
    "decoder" that grows the result back to full size, reusing the stem's finer detail.
    """

    def __init__(self, dim=64, depth=4, heads=4, n_classes=0):
        super().__init__()
        if n_classes:
            raise ValueError("TinySegFormer supports segmentation only (use TinyUNet for --classify)")
        self.n_classes = 0
        # cbr = convolution, batch normalisation, ReLU. i, o = channels in and out; s = step (2 halves the size).
        cbr = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.stem = nn.Sequential(cbr(1, 16, 2), cbr(16, 32, 2))                 # 1/4 size
        self.embed = nn.Conv2d(32, dim, 2, 2)                                    # one "token" per 8x8 patch
        self.pos = _PosConv(dim)
        # The transformer blocks: each lets every patch look at every other ("heads" ways at once).
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.0, batch_first=True,
                                                               norm_first=True, activation="gelu") for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        # The decoder.
        self.up1 = cbr(dim, 32, 1)
        self.fuse = cbr(64, 32, 1)
        self.head = nn.Sequential(cbr(32, 16, 1), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % 8, (-W) % 8                       # pad to multiple of 8
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        s4 = self.stem(x)
        g = self.embed(s4)
        n, c, h, w = g.shape
        t = g.flatten(2).transpose(1, 2)                  # grid -> list of patches (N, h*w, dim)
        for i, blk in enumerate(self.blocks):
            t = blk(t)
            if i == 0:
                t = self.pos(t, (h, w))
        g = self.norm(t).transpose(1, 2).reshape(n, c, h, w)          # list -> grid again
        # Grow back to 1/4 size, join with the stem's detail, then grow to full size.
        y = F.interpolate(self.up1(g), size=s4.shape[-2:], mode="bilinear", align_corners=False)
        y = self.fuse(torch.cat([y, s4], 1))
        y = F.interpolate(self.head(y), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return y[..., :H, :W]


# The two designs that can be trained, by name.
ARCHS = {"unet": TinyUNet, "transformer": TinySegFormer}


def build_model(arch="unet", n_classes=0, base=8):
    """Make an untrained network. base (the width) applies to the U-Net only."""
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch!r}; choose from {list(ARCHS)}")
    kw = {"base": base} if arch == "unet" else {}
    return ARCHS[arch](n_classes=n_classes, **kw)
