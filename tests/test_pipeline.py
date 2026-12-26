"""Tests for the pipeline: do frames travel through all stations correctly, and the AI model's shape.

The pipeline is stages in a row: RF source -> beamform -> enhance -> inference -> sink. An
*operator* is one station on that line; a *frame* is the data for one picture; the *sink* is the
last station. These tests use the CPU (ordinary processor) and very small data.
Run from the project folder:  python -m pytest tests/test_pipeline.py
"""
import numpy as np
import pytest
import torch

from scripts.common import grid
from src.ai.model import TinyUNet, n_params
from src.beamforming.geometry import element_positions
from src.beamforming.torch_das import TorchDAS
from src.enhancement.filters import Enhancer
from src.pipeline.operators import BeamformOp, CollectSink, EnhanceOp, InferOp, RFSource
from src.pipeline.runtime import Application
from src.simulation.ultrasound import default_t0, make_scatterers, simulate_plane_wave_rf


# A stand-in for the AI detector that always answers "no lesion" (all zeros), so that these tests
# need no trained model.
class _Det:
    def __call__(self, img):
        return torch.zeros_like(torch.as_tensor(img))


# Helper: n copies of one small simulated recording of raw echoes (RF data), and a beamformer
# (which turns echoes into a picture) that fits it.
def _frames(n=3):
    ex = element_positions()                 # positions of the probe's elements
    ang = np.array([-4.0, 4.0])              # two steering angles (tilts of the flat wave), degrees
    # Scatterers: tiny random reflecting points standing in for tissue.
    x, z, a = make_scatterers((-0.006, 0.006), (0.01, 0.025), 20, seed=1)
    t0 = default_t0(ex, ang)                 # time of the first recorded sample
    rf, _ = simulate_plane_wave_rf(x, z, a, ex, ang, 31.25e6, 7.813e6, 1540.0, 1400, t0)
    X, Z = grid(32, 64)                      # a coarse picture: 32 columns x 64 rows of pixels
    # TorchDAS = the delay-and-sum beamformer.
    return [rf] * n, TorchDAS(ex, X, Z, ang, 31.25e6, 1540.0, t0, device="cpu")


# Helper: assemble a complete small pipeline that streams 6 frames. The sink is returned too, so
# that a test can look at what arrived.
def _app():
    frames, das = _frames()
    sink = CollectSink()
    return Application().add_flow(RFSource(frames, 6), BeamformOp(das), EnhanceOp(Enhancer(["median"])),
                                  InferOp(_Det()), sink), sink


# If this fails: running the stations side by side loses, repeats or reorders frames, or some
# timings are no longer recorded.
def test_pipeline_threaded_processes_all_frames_in_order():
    app, sink = _app()
    # run(): every station works at once, each in its own thread, joined by queues (waiting trays).
    r = app.run(6)
    assert r["frames"] == 6 and [f["idx"] for f in sink.frames] == list(range(6))
    # Latency = time taken; "end_to_end" = from a frame entering the line to leaving it.
    assert {"beamform", "enhance", "inference", "end_to_end"} <= set(r["latency"])


# If this fails: one station crashing freezes the whole pipeline (or the error is silently lost).
def test_pipeline_reports_a_failing_station_instead_of_freezing():
    class Boom(EnhanceOp):
        def compute(self, f):
            raise ValueError("boom")

    frames, das = _frames()
    app = Application().add_flow(RFSource(frames, 8), BeamformOp(das), Boom(None),
                                 InferOp(_Det()), CollectSink())
    with pytest.raises(ValueError, match="boom"):
        app.run(8)


# If this fails: the timings are inconsistent, with a frame's total time well below the sum of its stages.
def test_pipeline_serial_latency_is_sum_of_stages():
    app, _ = _app()
    r = app.run_serial(5)                    # one frame at a time
    st = r["latency"]
    # The total must be at least 90% of beamform + enhance + inference (average milliseconds).
    parts = sum(st[k]["mean_ms"] for k in ("beamform", "enhance", "inference"))
    assert st["end_to_end"]["mean_ms"] >= 0.9 * parts


# If this fails: the AI model returns a map of the wrong size, or has grown too big to be "tiny".
def test_unet_shapes_and_size():
    m = TinyUNet().eval()                    # U-Net: the AI network; eval = "use, do not train" mode
    # The output must be the same size as the input, also for an awkward size like 100 x 77.
    for hw in ((256, 128), (100, 77)):
        assert m(torch.rand(1, 1, *hw)).shape == (1, 1, *hw)
    assert n_params(m) < 300_000             # parameters (weights): the model's adjustable numbers


# If this fails: the transformer (the second AI design) does not give a mask the size of its input, or
# it silently accepts a classifier it does not have.
def test_transformer_segmenter_shapes_and_guard():
    import pytest
    from src.ai.model import build_model
    m = build_model("transformer").eval()
    for hw in ((256, 128), (256, 256), (100, 77)):
        assert m(torch.rand(1, 1, *hw)).shape == (1, 1, *hw)
    with pytest.raises(ValueError):
        build_model("transformer", n_classes=3)
