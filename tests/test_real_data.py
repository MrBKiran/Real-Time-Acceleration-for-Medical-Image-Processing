"""Checks the angle alignment used to convert the real Zenodo recordings.

``scripts/convert_zenodo_mat.py`` turns real raw echo recordings (downloaded from the Zenodo
website) into the file the pipeline reads, so it sits before the pipeline's first stage. These
tests use made-up numbers, so no download is needed.
Run from the project folder:  python -m pytest tests/test_real_data.py

Why alignment matters: the probe's *elements* (tiny speaker-microphones) fire one slightly after
another to tilt the flat wave (the *steering angle*). The recording starts when the first element
fires, but the beamformer (which turns echoes into a picture) measures time from when the wave
crosses the middle of the probe, so each angle's recording has to be shifted in time.
"""
import numpy as np
import torch

from scripts.convert_zenodo_mat import align, steering_from_delays
from src.beamforming.geometry import element_positions
from src.beamforming.grid import create_grid
from src.beamforming.torch_das import TorchDAS


# If this fails: deep parts of real pictures are boosted by the wrong amount (TGC).
def test_depth_boost_grows_with_depth():
    ex = element_positions()
    X, Z = create_grid(-0.005, 0.005, 0.010, 0.020, nx=8, nz=11)
    rf = torch.randn(1, len(ex), 1200, generator=torch.Generator().manual_seed(0))
    flat = TorchDAS(ex, X, Z, [0.0], 31.25e6, device="cpu").envelope(rf)
    boosted = TorchDAS(ex, X, Z, [0.0], 31.25e6, device="cpu", tgc=10.0).envelope(rf)
    # 10 dB per cm: at 1 cm depth the gain is 10 dB, at 2 cm it is 20 dB (ten times in strength).
    assert torch.allclose(boosted[0], flat[0] * 10 ** 0.5) and torch.allclose(boosted[-1], flat[-1] * 10)


# If this fails: the angle or time shift worked out from the scanner's firing delays is wrong, and
# pictures from real recordings would be misplaced.
def test_angle_and_centre_delay_are_recovered_from_element_delays():
    ex, c = element_positions(), 1540.0       # element positions (m), speed of sound (m/s)
    for tilt in (-16.0, 0.0, 9.0):                                    # physical tilt of the wave
        delays = ex * np.sin(np.deg2rad(tilt)) / c                    # when each element fires (s)
        delays -= delays.min()                                        # scanner: first element fires at 0
        # delays[None] turns the list into a table with one row (one angle).
        angle, centre = steering_from_delays(delays[None], ex, c)
        assert np.isclose(angle[0], -tilt, atol=1e-6)                 # sign convention of the beamformer
        # The delay at the middle of the probe equals the average firing time.
        assert np.isclose(centre[0], delays.mean(), atol=1e-12)


# If this fails: align() shifts recordings by the wrong amount, in the wrong direction, or only by
# whole samples, which would blur or move the picture.
def test_align_moves_a_pulse_by_a_fraction_of_a_sample():
    fs, n = 31.25e6, np.arange(512)           # sampling frequency (per second), sample numbers
    # A smooth bump (pulse) that peaks at sample number `at`.
    pulse = lambda at: np.exp(-0.5 * ((n - at) / 4.0) ** 2)
    # Shift by 10.5 samples: the bump at sample 200 should move earlier, to 189.5.
    # [None, None] adds the "angle" and "channel" (one element's recording) dimensions.
    out = align(pulse(200.0)[None, None], np.array([10.5 / fs]), fs)
    assert np.abs(out[0, 0] - pulse(189.5)).max() < 1e-3
