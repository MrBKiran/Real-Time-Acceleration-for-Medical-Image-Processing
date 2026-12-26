"""Concrete operators: RF source -> beamform -> enhance -> infer -> sink.

These are the actual stations of the pipeline (an *operator* is one station on the line; the
*sink* is the last one, where frames end up). ``runtime.py`` calls them one after another.

Each station receives a *frame* (a dictionary holding the data for one picture), adds its own
result to it and passes it on:

    RFSource    -> "idx" (frame number), "rf" (raw echo recordings)
    BeamformOp  -> "env" (echo strength), "bmode_raw" (grey picture)
    MotionOp    -> "motion_mm" (how far the tissue moved since the previous picture)
    EnhanceOp   -> "bmode" (cleaned grey picture)
    InferOp     -> "prob" (the AI's map of suspected lumps), and "class_prob" with a classifier
    CollectSink -> keeps copies of the pictures for display
"""
from __future__ import annotations

import numpy as np
import torch

from src.pipeline.runtime import Operator, SourceOperator
from src.signal.torch_ops import envelope, log_compress


class RFSource(SourceOperator):
    """Streams pre-recorded / simulated RF frames, mimicking an ADC front end.

    ``fps`` throttles to a real acquisition rate (None = as fast as possible).
    """
    # RF data = the raw, unprocessed echo recordings. ADC = the chip that turns the probe's
    # voltages into numbers. Here the frames come from memory instead of from real hardware.
    # fps = frames per second.
    name = "rf_source"

    def __init__(self, frames, n_frames=None, fps=None):
        self.frames = frames          # list of (n_angles, nch, ns) arrays
        # In that shape: n_angles = shots at different steering angles (tilts of the wave),
        # nch = channels (one recording per probe element, the tiny speaker-microphones),
        # ns = samples (numbers) in each recording.
        self.n_frames, self.fps = n_frames, fps
        self._next = 0.0              # the clock time at which the next frame may be released

    def generate(self, i):
        import time
        # End the stream once n_frames have been sent (None = no limit set here).
        if self.n_frames is not None and i >= self.n_frames:
            return None
        # Slow down on purpose if fps was given: release one frame every 1/fps seconds. If the
        # line is already running behind that rhythm, send the frame at once.
        if self.fps:
            now = time.perf_counter()
            self._next = max(self._next + 1.0 / self.fps, now) if i else now + 1.0 / self.fps
            if self._next > now:
                time.sleep(self._next - now)
        # When the list of recordings runs out, start again from the first one.
        return {"idx": i, "rf": self.frames[i % len(self.frames)]}


# Beamforming: work out where each echo came from, and so build a picture from the recordings.
class BeamformOp(Operator):
    name = "beamform"

    # das is the delay-and-sum (DAS) beamformer (see torch_das.py).
    # dynamic_range: how wide a span of echo strengths is shown, in decibels (dB, a log scale).
    def __init__(self, das, dynamic_range=60.0):
        self.das, self.dr = das, dynamic_range

    def setup(self):          # no warm-up is done here
        # LUTs (look-up tables of echo arrival times, worked out once and then reused) are made
        # by the beamformer when it sees the first frame.
        pass  # LUTs are built lazily on the first frame (needs the record length)

    def compute(self, f):
        # Envelope = the strength of the echo at each pixel, ignoring the fast wiggle.
        env = self.das.envelope(f["rf"])
        # Log compression: take the logarithm so that faint and strong echoes are both visible.
        # The result is the B-mode (grey) picture, with values from 0 (black) to 1 (white).
        f["bmode_raw"] = log_compress(env, self.dr)
        f["env"] = env
        return f


# Enhancement: reduce speckle, the grainy texture of ultrasound pictures.
class EnhanceOp(Operator):
    name = "enhance"

    # enhancer is a chain of filters (by default median then bilateral, see filters.py).
    def __init__(self, enhancer):
        self.enh = enhancer

    def compute(self, f):
        f["bmode"] = self.enh(f["bmode_raw"])     # the raw picture is kept too, to compare
        return f


# Inference = using the trained AI model on a new picture. The job here is segmentation: marking
# the pixels that look like part of a lesion (a suspected lump).
class InferOp(Operator):
    name = "inference"

    # detector is the wrapped AI model (LesionDetector). thr (a probability cut-off) is stored
    # but not used by this class.
    def __init__(self, detector, thr=0.5):
        self.det, self.thr = detector, thr

    def setup(self):
        # Warm-up: run the model once on a blank 256 x 128 picture, so that the slow first-time
        # start-up does not happen on the first real frame.
        self.det(torch.zeros(256, 128))

    def compute(self, f):
        # For every pixel, a number from 0 to 1: how strongly the model thinks it is lesion. A model
        # trained with --classify also says benign / malignant / normal ("class_prob").
        if getattr(self.det, "classes", None):
            f["prob"], f["class_prob"] = self.det.segment_and_classify(f["bmode"])
        else:
            f["prob"] = self.det(f["bmode"])
        return f


class MotionOp(Operator):
    """Speckle-tracking motion estimate between consecutive frames (optical flow).

    Adds ``motion_mm`` = (lateral, axial) displacement since the previous frame.
    Runs on the raw (unfiltered) B-mode: speckle is the pattern being tracked.
    """
    # Lateral = sideways, axial = in depth. "Speckle tracking": the grain in the picture moves with the
    # tissue, so following the grain from one picture to the next shows how the tissue (or probe) moved.
    name = "motion"

    # dx_mm, dz_mm: the size of one pixel in millimetres (sideways, depth).
    def __init__(self, dx_mm, dz_mm, key="bmode_raw"):
        self.dx, self.dz, self.key = dx_mm, dz_mm, key
        self._prev = None          # the previous picture

    def setup(self):
        self._prev = None          # a new run starts without a previous picture

    def compute(self, f):
        from src.motion.flow import bulk_motion, dense_flow
        cur = f[self.key].detach().cpu().numpy()
        # The first picture has nothing to compare with, so it reports no movement.
        f["motion_mm"] = (0.0, 0.0) if self._prev is None else bulk_motion(dense_flow(self._prev, cur), self.dx, self.dz)
        self._prev = cur
        return f


class CollectSink(Operator):
    """Keeps (a decimated subset of) result frames for display / video."""
    # "Decimated subset" means only every keep_every-th frame (1 = all of them).
    name = "sink"

    def __init__(self, keep_every=1, to_cpu=True):
        self.keep_every, self.to_cpu = keep_every, to_cpu
        self.frames = []          # the kept results collect here

    def compute(self, f):
        if f["idx"] % self.keep_every == 0:       # is this one of the frames to keep?
            # .get() gives None when that station was not in the line.
            out = {"idx": f["idx"], "motion_mm": f.get("motion_mm"), "class_prob": f.get("class_prob")}
            # Keep just the pictures to be shown. With to_cpu, move them from GPU memory to
            # ordinary memory as NumPy arrays (a tensor is an array that can live on the GPU,
            # the graphics processor).
            for k in ("bmode_raw", "bmode", "prob"):
                if k in f:
                    out[k] = f[k].detach().cpu().numpy() if self.to_cpu else f[k]
            self.frames.append(out)
        return f
