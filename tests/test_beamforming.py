"""Tests for beamforming: turning raw echo recordings (RF data) into a picture.

A test is code that checks that other code still does what it should. These simulate tiny "point"
reflectors at known places, beamform the echoes, and check that they show up where they should.
This covers the first processing stage of the pipeline.
Run from the project folder:  python -m pytest tests/test_beamforming.py

Words:
* element: one tiny speaker-microphone in the probe (128 in a line).
* plane wave / steering angle: a flat wavefront fired by all elements, possibly tilted.
* beamforming (delay-and-sum, DAS): for each pixel, pick from every element the sample (number)
  where its echo would arrive, and add them up.
* envelope: the strength of the echo, ignoring the fast wiggle.
* IQ mode: first strip off the fast 7.8 MHz wiggle (IQ demodulation), then beamform.
  RF mode: beamform the raw wiggle itself, which needs much finer pixel spacing in depth.
* x = sideways position, z = depth, both in metres.
"""
import numpy as np
import torch

from scripts.common import grid
from src.beamforming.compound import coherent_compound
from src.beamforming.geometry import element_positions
from src.beamforming.torch_das import TorchDAS
from src.signal.torch_ops import envelope, log_compress
from src.simulation.ultrasound import default_t0, make_scatterers, simulate_plane_wave_rf

# Sampling frequency (per second), ultrasound wave frequency (Hz) and speed of sound (m/s).
FS, FC, C = 31.25e6, 7.813e6, 1540.0
EX = element_positions()          # sideways position of each element


# Helper (not a test): simulate the echoes from the points in `pts`, each given as
# (x, z, strength), beamform them, and return the envelope picture and what was used to make it.
def _point_image(angles, pts, nx=96, nz=160, mode="iq"):
    x, z, a = zip(*pts)                      # separate lists of x, z and strength
    t0 = default_t0(EX, angles, C)           # time (s) of the first recorded sample
    # 2200 samples are recorded for each element and angle.
    rf, _ = simulate_plane_wave_rf(np.array(x), np.array(z), np.array(a), EX, angles, FS, FC, C, 2200, t0)
    X, Zg = grid(nx, nz)                     # position of every pixel: nz rows by nx columns
    das = TorchDAS(EX, X, Zg, angles, FS, C, t0, device="cpu", mode=mode, fc=FC)
    env = das.envelope(rf).numpy()
    return env, X, Zg, das, rf, t0


# If this fails: a single reflector appears in the wrong place, so the arrival-time geometry is broken.
def test_point_target_is_localised():
    pts = [(0.002, 0.025, 1.0)]              # one point: 2 mm to the side, 25 mm deep
    env, X, Z, *_ = _point_image(np.array([-6.0, 0.0, 6.0]), pts)
    # Find the brightest pixel; it must be within 0.4 mm of the true position.
    iz, ix = np.unravel_index(env.argmax(), env.shape)
    assert abs(X[iz, ix] - 0.002) < 0.4e-3
    assert abs(Z[iz, ix] - 0.025) < 0.4e-3


# If this fails: two reflectors are not both bright where they really are, for example because the sign of
# the steering angle is the wrong way round or the picture is blurred or shifted.
def test_two_targets_resolved_and_angle_sign_convention():
    pts = [(-0.003, 0.02, 1.0), (0.004, 0.032, 1.0)]
    # PSF (point spread function) = the small blob that one single point turns into in the picture.
    env, X, Z, *_ = _point_image(np.array([-8.0, 0.0, 8.0]), pts, nx=120, nz=900)  # fine grid: PSF is ~0.12 mm in z
    for px, pz, _ in pts:  # peak near each target
        win = (abs(X - px) < 1e-3) & (abs(Z - pz) < 1e-3)    # pixels within 1 mm of the target
        assert env[win].max() > 0.8 * env.max()              # nearly as bright as the brightest spot


# If this fails: the fast beamformer (TorchDAS) no longer agrees with the slow, easy-to-read NumPy one.
def test_torch_matches_numpy_reference():
    angles = np.array([-5.0, 0.0, 5.0])
    pts = [(0.0, 0.02, 1.0), (0.004, 0.03, 0.7)]
    env, X, Z, das, rf, t0 = _point_image(angles, pts, nx=48, nz=400, mode="rf")  # fine dz: RF mode needs it
    # The slow version. "Compounding" = make one picture per angle and average them.
    ref = coherent_compound(rf, X, Z, EX, angles, fs=FS, c=C, t0=t0)
    got = das(rf).numpy()  # rf mode -> real
    # references differ only in apodisation (static Hann vs dynamic Hann) -> compare envelopes' peaks
    # Apodisation = trusting middle elements more than edge ones when adding; Hann is the curve used.
    # The Hilbert transform is the maths tool that computes the envelope of a wiggling signal.
    e_ref = np.abs(__import__("scipy.signal").signal.hilbert(ref, axis=0))
    e_got = envelope(torch.tensor(got), 0).numpy()
    # (row, column) of the brightest pixel in each picture: at most one pixel apart.
    pr = np.array(np.unravel_index(e_ref.argmax(), e_ref.shape))
    pg = np.array(np.unravel_index(e_got.argmax(), e_got.shape))
    assert np.abs(pr - pg).max() <= 1   # target sits between two laterally coarse pixels -> near-tie
    # Correlation: 1 means the two pictures get brighter and darker exactly together.
    c = np.corrcoef(e_ref.ravel(), e_got.ravel())[0, 1]
    assert c > 0.9


# If this fails: TorchDAS gives different pictures depending on whether it stores its delays in a
# look-up table (LUT) or works them out again each time.
def test_lut_and_on_the_fly_paths_agree():
    angles = np.array([-4.0, 4.0])
    env, X, Z, das, rf, t0 = _point_image(angles, [(0.0, 0.02, 1.0)], nx=32, nz=48)
    # lut_budget_bytes=0 allows no memory for the table, which forces the recalculation.
    das2 = TorchDAS(EX, X, Z, angles, FS, C, t0, device="cpu", lut_budget_bytes=0, fc=FC)
    a, b = das(rf), das2(rf)
    # The biggest difference must be tiny compared with the biggest value.
    assert (a - b).abs().max() < 1e-4 * a.abs().max()


# If this fails: finding the envelope or log compression is wrong, so grey levels would be wrong.
def test_envelope_of_sinusoid_is_flat():
    t = torch.arange(1024)
    s = torch.cos(2 * np.pi * 0.125 * t)[:, None]   # an even wiggle of strength 1, 8 samples long each
    e = envelope(s, 0)
    # Its envelope should be a flat line at 1 (only the middle part is checked).
    assert torch.allclose(e[100:900], torch.ones(800, 1), atol=1e-3)
    # Log compression (logarithm of the strength, so faint and strong both show) must give 0 to 1.
    lc = log_compress(e)
    assert lc.max() <= 1 and lc.min() >= 0


# If this fails: points land in the wrong place, brightness no longer follows the reflector's
# strength, or IQ mode no longer reads the peak higher than RF mode.
def test_iq_peak_position_and_amplitude_on_target_centred_grid():
    angles = np.array([-6.0, 0.0, 6.0])
    pts = [(0.0, 0.02, 1.0), (0.004, 0.03, 0.7)]     # two points, of strength 1.0 and 0.7
    t0 = default_t0(EX, angles, C)
    rf, _ = simulate_plane_wave_rf(*zip(*pts), EX, angles, FS, FC, C, 2200, t0)
    peaks = {}                                       # brightest value, per (mode, strength)
    for mode in ("iq", "rf"):
        for px, pz, pa in pts:
            # A small and very fine grid of pixels centred on this one point.
            X, Z = np.meshgrid(np.linspace(px - 1e-3, px + 1e-3, 41), np.linspace(pz - 0.5e-3, pz + 0.5e-3, 101))
            e = TorchDAS(EX, X, Z, angles, FS, C, t0, device="cpu", mode=mode, fc=FC).envelope(rf).numpy()
            iz, ix = np.unravel_index(e.argmax(), e.shape)
            # Within 0.05 mm sideways and 0.03 mm in depth of the truth.
            assert abs(X[iz, ix] - px) < 50e-6 and abs(Z[iz, ix] - pz) < 30e-6
            peaks[mode, pa] = e.max()
    # A "scatterer" is a tiny reflecting point.
    assert abs(peaks["iq", 0.7] / peaks["iq", 1.0] - 0.7) < 0.08       # amplitude is linear in scatterer strength
    # "Interpolation" = blending two neighbouring samples; the "carrier" is the fast ultrasound wiggle.
    # linear interpolation of the 4-samples/cycle carrier makes rf mode read low (documented reason for IQ)
    assert peaks["iq", 1.0] > peaks["rf", 1.0]


# If this fails: IQ mode breaks on a coarse grid (the cheap kind the pipeline uses), giving a smeared,
# shifted or fake spot.
def test_iq_is_stable_on_coarse_grid_where_rf_aliases():
    """dz = 0.18 mm > lambda/2: IQ must still give a clean, centred point response."""
    # dz = spacing between pixel rows; lambda = wavelength, the length of one wiggle (about 0.2 mm).
    # Aliasing = a wiggle sampled too sparsely looks like a different one. Only IQ is run here.
    pts = [(0.001, 0.025, 1.0)]
    env, X, Z, *_ = _point_image(np.array([-6.0, 0.0, 6.0]), pts, nx=96, nz=256)
    iz, ix = np.unravel_index(env.argmax(), env.shape)
    assert abs(Z[iz, ix] - 0.025) < 0.3e-3 and abs(X[iz, ix] - 0.001) < 0.3e-3
    # Pixels more than 2 mm away (in depth or sideways) must be below a quarter of the peak.
    far = (abs(Z - 0.025) > 2e-3) | (abs(X - 0.001) > 2e-3)
    assert env[far].max() < 0.25 * env.max()
