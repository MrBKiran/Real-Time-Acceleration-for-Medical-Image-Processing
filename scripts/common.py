"""Shared helpers for the command-line scripts.

This file is not run on its own. Scripts, the Holoscan app and some tests import from it: the
simulated test scene, the picture grid, loading a data file and building the beamformer. So it
serves the start of the pipeline, preparing the data and tools for the first stages.

Words: *RF data* = the raw echo recordings from the probe. *Beamforming* = working out where each
echo came from, to make a picture. *Phantom* = a pretend block of tissue with objects at known
places, used for testing.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.beamforming.geometry import element_positions
from src.beamforming.grid import create_grid
from src.beamforming.torch_das import TorchDAS
from src.simulation.ultrasound import default_t0, make_scatterers, simulate_plane_wave_rf

# Numbers describing the probe and the recording (units: hertz, metres, seconds).
# FS = sampling frequency (measurements per second), FC = frequency of the ultrasound wave,
# C = speed of sound in soft tissue (metres per second).
FS, FC, C = 31.25e6, 7.813e6, 1540.0
# N_EL = number of elements (tiny speaker-microphones in the probe), PITCH = spacing between them.
N_EL, PITCH = 128, 195.3e-6
# The area that gets pictured: X_LIM = left and right edge, Z_LIM = shallowest and deepest point.
X_LIM, Z_LIM = (-0.012, 0.012), (0.005, 0.050)

# tissue-mimicking lesions used by the simulated sequence (metres)
# Each is an ellipse: (cx, cz) = centre (sideways, depth), (rx, rz) = half-width and half-height.
# gain multiplies the echo strength inside: 0 = anechoic (no echo, black), below 1 = hypoechoic
# (weak, dark grey), above 1 = hyperechoic (strong, bright).
LESIONS = [
    dict(name="anechoic cyst", cx=-0.0045, cz=0.022, rx=0.0040, rz=0.0035, gain=0.0),
    dict(name="hypoechoic",    cx=0.0050, cz=0.016, rx=0.0035, rz=0.0030, gain=0.12),
    dict(name="hyperechoic",   cx=0.0020, cz=0.037, rx=0.0035, rz=0.0035, gain=3.0),
]


# A picture is a grid of pixels: nz rows (depth) by nx columns (sideways). This returns two
# tables, X and Z, giving the position in metres of every pixel.
def grid(nx=128, nz=256):
    return create_grid(*X_LIM, *Z_LIM, nx=nx, nz=nz)


# Make the mask (the answer sheet: 1 where there is lesion, 0 elsewhere) for the simulated scene.
# shift = how far (m) the tissue has moved sideways; which = lesion numbers wanted (None = all).
def lesion_mask(X, Z, shift=0.0, which=None):
    m = np.zeros(X.shape, np.uint8)
    for i, l in enumerate(LESIONS):
        if which is not None and i not in which:
            continue
        # Move the centre sideways. If it leaves one side of the area it comes back in at the other.
        cx = l["cx"] + shift
        wrap = X_LIM[1] - X_LIM[0]
        cx = (cx - X_LIM[0]) % wrap + X_LIM[0]
        # Add the pixels that fall inside this ellipse to the mask.
        m |= (((X - cx) / l["rx"]) ** 2 + ((Z - l["cz"]) / l["rz"]) ** 2 < 1).astype(np.uint8)
    return m


def simulate_sequence(n_frames=12, angles_deg=(-8, -4, 0, 4, 8), step_mm=0.15,
                      density=40.0, seed=0, noise_db=-30.0, n_samples=2400, log=print):
    """Simulated moving-tissue acquisition: returns dict ready for np.savez."""
    # A frame = the data for one picture. angles_deg: steering angles (tilts of the flat "plane
    # wave" sent by the probe). step_mm: sideways movement from one frame to the next.
    # density: scatterers per square millimetre. seed: starting value of the random numbers (same
    # seed = same result). noise_db: added electronic noise relative to the signal, in decibels
    # (dB, a log scale). n_samples: numbers recorded per element. log: where messages go.
    ex = element_positions(N_EL, PITCH)          # sideways position of each element
    # Scatterers = many tiny random reflecting points standing in for tissue (x, z = position,
    # a = strength). Those inside the lesions are made weaker or stronger.
    x, z, a = make_scatterers(X_LIM, Z_LIM, density, LESIONS, seed=seed)
    # t0 = the time (s) of the first recorded sample, chosen so that no early echo is missed.
    t0 = default_t0(ex, angles_deg, C)
    w = X_LIM[1] - X_LIM[0]                      # width of the area
    frames = []
    t = time.time()                              # to report how long this is taking
    for k in range(n_frames):
        # Tissue motion: move all scatterers k steps sideways, wrapping round at the edge.
        xs = ((x - X_LIM[0] + k * step_mm * 1e-3) % w + X_LIM[0]).astype(np.float32)
        # Calculate the raw echoes (RF data) this scene would give: one per angle and element.
        rf, _ = simulate_plane_wave_rf(xs, z, a, ex, angles_deg, FS, FC, C, n_samples, t0,
                                       noise_db=noise_db, seed=seed + k)
        frames.append(rf)
        log(f"  simulated frame {k+1}/{n_frames} ({time.time()-t:.0f}s)")
    # Bundle the recordings together with the numbers needed to beamform them.
    return dict(rf=np.stack(frames), angles=np.asarray(angles_deg, float), t0=t0, fs=FS, fc=FC, c=C,
                pitch=PITCH, n_el=N_EL, step=step_mm * 1e-3, x_lim=X_LIM, z_lim=Z_LIM)


# An .npz file holds several named arrays (tables of numbers). Read them all into a dictionary.
# allow_pickle=False refuses stored Python objects, which could run code when loaded.
def load_npz(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


# Build the delay-and-sum (DAS) beamformer for one data set. meta = the dictionary from load_npz.
# device: "cpu", "cuda" (NVIDIA graphics processor, GPU) or "auto" (GPU if there is one).
# Returns the beamformer and the X, Z pixel positions.
def make_das(meta, nx=128, nz=256, device="auto", **kw):
    ex = element_positions(int(meta["n_el"]), float(meta["pitch"]))
    X, Z = create_grid(*meta["x_lim"], *meta["z_lim"], nx=nx, nz=nz)
    kw.setdefault("fc", float(meta["fc"]))       # the probe's frequency, as stored with the data
    # Depth boost (dB per cm) for recordings of material that absorbs sound; simulated data has none.
    kw.setdefault("tgc", float(meta.get("tgc", 0.0)))
    # t0 is one number, or one number per angle (real recordings).
    return TorchDAS(ex, X, Z, meta["angles"], float(meta["fs"]), float(meta["c"]),
                    np.asarray(meta["t0"], float), device=device, **kw), X, Z


def pick_angles(d, sel):
    """A copy of a data set keeping only the steering angles numbered in sel (angles, t0 and recordings)."""
    out = dict(d, angles=d["angles"][sel], rf=d["rf"][:, sel])
    if np.ndim(d["t0"]):                          # one start time per angle: keep the matching ones
        out["t0"] = d["t0"][sel]
    return out


def build_components(npz_path, ckpt, device="auto"):
    """Used by the Holoscan entry point: returns (frames, [bf, motion, enh, infer, sink])."""
    # ckpt = checkpoint, the file of the saved AI model. These imports sit inside the function so
    # that they are only loaded when this function is used.
    from src.ai.infer import LesionDetector
    from src.enhancement.filters import Enhancer
    from src.pipeline.operators import BeamformOp, CollectSink, EnhanceOp, InferOp, MotionOp
    d = load_npz(npz_path)
    das, X, Z = make_das(d, device=device)
    # MotionOp needs the size of one pixel in millimetres, to turn a movement in pixels into mm.
    motion = MotionOp((X[0, 1] - X[0, 0]) * 1e3, (Z[1, 0] - Z[0, 0]) * 1e3)
    # The stations: beamform, track movement, enhance (clean the picture), AI inference, and the sink.
    return list(d["rf"]), [BeamformOp(das), motion, EnhanceOp(Enhancer()),
                           InferOp(LesionDetector(ckpt, device)), CollectSink()]
