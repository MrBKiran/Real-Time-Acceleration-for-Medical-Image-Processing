"""NVIDIA Holoscan deployment of the same pipeline (Holoscan SDK, Python API).

WHAT IT IS FOR
Holoscan is NVIDIA's software kit for live sensor pipelines (it runs on Linux only). This file
plugs the same stations (RF source -> beamform -> enhance -> AI inference -> sink) into it. It is
an alternative to ``runtime.py``: the ultrasound maths is the same, only the "engine" differs.

STATUS: written against the public Holoscan Python API but NOT executed in the
development container (it has no NVIDIA GPU / Holoscan SDK).  Run it inside the
official container, e.g.

    docker run --rm -it --gpus all -v "$PWD":/work -w /work \
        nvcr.io/nvidia/clara-holoscan/holoscan:v2.9.0-dgpu \
        python -m src.pipeline.holoscan_app --rf data/processed/zenodo.npz --ckpt models/tinyunet.pt

(A *container* is a ready-packaged Linux environment, here started by the program Docker; -v and
-w share your project folder with it. The container may still need some of requirements.txt
installed.) --rf is the file of raw echo recordings (RF data), --ckpt is the saved AI model
(checkpoint) and --frames is how many frames to process.

The operators only delegate to the framework-independent callables used by the
standalone runtime (TorchDAS / Enhancer / LesionDetector), so numerical results
are identical.  The Holoscan/CUDA hand-off point is the torch tensor on the GPU.

Words: an *operator* is one station on the line; a *frame* is the data for one picture; *CUDA* is
NVIDIA's way of programming its GPUs (graphics processors); a *tensor* is an array that can live
on the GPU.
"""
from __future__ import annotations

import argparse

import numpy as np

# Try to load Holoscan. If it is not installed, remember that, so that just importing this file
# does not crash.
try:
    from holoscan.conditions import CountCondition
    from holoscan.core import Application, Operator, OperatorSpec
    HAVE_HOLOSCAN = True
except ImportError:                     # pragma: no cover
    HAVE_HOLOSCAN = False
    Operator = object


# The Holoscan versions of the stations are only defined when Holoscan is installed.
if HAVE_HOLOSCAN:
    # First station: sends out one recorded frame each time Holoscan asks for one.
    class RFSourceOp(Operator):
        def __init__(self, fragment, frames, *a, **k):
            # fragment = the Holoscan app this station belongs to; a and k are passed straight on.
            super().__init__(fragment, *a, **k)
            self.frames, self.i = frames, 0         # i counts the frames sent so far

        def setup(self, spec: OperatorSpec):
            spec.output("rf")                       # declare one exit, called "rf"

        def compute(self, op_input, op_output, context):
            # emit = push data out of an exit. The list of recordings repeats when it runs out.
            op_output.emit({"idx": self.i, "rf": self.frames[self.i % len(self.frames)]}, "rf")
            self.i += 1

    # Middle stations: an adapter that lets a station from operators.py run inside Holoscan.
    class _Wrap(Operator):
        """Holoscan operator that delegates to a runtime Operator."""
        def __init__(self, fragment, inner, *a, **k):
            super().__init__(fragment, *a, **k)
            self.inner = inner                      # the station that does the real work

        def start(self):
            # Holoscan calls start() before the first frame: do the warm-up (slow one-time work).
            self.inner.setup()

        def setup(self, spec: OperatorSpec):
            spec.input("in")                        # one entrance
            spec.output("out")                      # one exit

        def compute(self, op_input, op_output, context):
            # Take a frame from the entrance, let the inner station process it, send it on.
            op_output.emit(self.inner.compute(op_input.receive("in")), "out")

    # Last station: receives frames and has no exit.
    class SinkOp(Operator):
        def __init__(self, fragment, inner, *a, **k):
            super().__init__(fragment, *a, **k)
            self.inner = inner

        def setup(self, spec: OperatorSpec):
            spec.input("in")

        def compute(self, op_input, op_output, context):
            self.inner.compute(op_input.receive("in"))

    # The whole line: creates the Holoscan stations and connects them.
    class UltrasoundApp(Application):
        # ops = the [beamform, motion, enhance, inference, sink] stations from operators.py.
        def __init__(self, frames, ops, n_frames=200):
            super().__init__()
            self._frames, self._ops, self._n = frames, ops, n_frames

        def compose(self):
            # Holoscan calls compose() to build the line. CountCondition stops the source after
            # n_frames frames.
            src = RFSourceOp(self, self._frames, CountCondition(self, self._n), name="rf_source")
            *procs, sink = self._ops                       # e.g. beamform, motion, enhance, inference | sink
            wrapped = [_Wrap(self, o, name=o.name) for o in procs]
            sink_ = SinkOp(self, sink, name="sink")
            # Connect each station's exit to the next station's entrance.
            self.add_flow(src, wrapped[0], {("rf", "in")})
            for a_, b_ in zip(wrapped, wrapped[1:]):
                self.add_flow(a_, b_, {("out", "in")})
            self.add_flow(wrapped[-1], sink_, {("out", "in")})


# What happens when the file is run from the command line.
def main():                              # pragma: no cover
    if not HAVE_HOLOSCAN:
        raise SystemExit("Holoscan SDK not installed - use `python -m scripts.run_pipeline` for the standalone runtime.")
    from scripts.common import build_components
    # Read the command-line options.
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf", required=True)
    ap.add_argument("--ckpt", default="models/tinyunet.pt")
    ap.add_argument("--frames", type=int, default=200)
    a = ap.parse_args()
    # Load the recordings, create the stations, then run the app.
    frames, ops = build_components(a.rf, a.ckpt)
    UltrasoundApp(frames, ops, a.frames).run()


if __name__ == "__main__":
    main()
