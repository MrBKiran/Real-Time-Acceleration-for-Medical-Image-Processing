"""Checks the depth boost and the timing used for the real Zenodo recordings.

``scripts/convert_zenodo_mat.py`` turns real raw echo recordings (downloaded from the Zenodo
website) into the file the pipeline reads, so it sits before the pipeline's first stage. These
tests use made-up numbers, so no download is needed.
Run from the project folder:  python -m pytest tests/test_real_data.py

Why timing matters: the probe's *elements* (tiny speaker-microphones) fire one slightly after
another to tilt the flat wave (the *steering angle*). The recording starts when the first element
fires, but the beamformer (which turns echoes into a picture) measures time from when the wave
crosses the middle of the probe, so each angle has its own start time (t0).
The whole conversion, from files to picture, is checked in tests/test_convert_zenodo.py.
"""
import numpy as np
import torch

from scripts.convert_zenodo_mat import steering_from_delays
from scripts.evaluate_real import oval_mask, score_marks
from scripts.evaluate_unseen import judge_picture
from src.beamforming.geometry import element_positions
from src.beamforming.grid import create_grid
from src.beamforming.torch_das import TorchDAS


# If this fails: the second test block's scorer counts targets or false alarms wrongly.
def test_unseen_block_scoring():
    X, Z = np.meshgrid(np.linspace(-0.01, 0.01, 100), np.linspace(0.0, 0.02, 100))     # metres
    outline = {"cyst": [[-5, 5, 3, 3]], "shade": [[5, 15, 3, 3]], "ignore": [[5, 5, 3, 3]]}    # mm
    prob = (oval_mask(X, Z, outline["cyst"][0]) | oval_mask(X, Z, outline["ignore"][0])).astype(float)
    found, false, _ = judge_picture(prob, X, Z, outline)
    assert found == {"cyst": [True], "shade": [False]} and false == 0    # marking "ignore" is no alarm
    assert judge_picture(prob, X, Z, {})[1] == 2                        # with no targets, both marks are


# If this fails: the score for WHERE the AI points is wrong.
def test_marks_are_judged_by_where_they_are():
    truth = np.zeros((64, 64), bool)
    truth[10:30, 10:30] = True
    on_lump = truth.astype(float)
    elsewhere = np.zeros((64, 64))
    elsewhere[40:60, 40:60] = 1.0
    assert score_marks(on_lump, truth) == (True, 1.0, 0)
    assert score_marks(elsewhere, truth) == (False, 0.0, 1)          # a mark, but in the wrong place
    assert score_marks(elsewhere * 0, truth * False) == (False, 1.0, 0)   # no lump, nothing marked
    speck = np.zeros((64, 64))
    speck[0:3, 0:3] = 1.0                                             # too small to count
    assert score_marks(speck, truth) == (False, 0.0, 0)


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
