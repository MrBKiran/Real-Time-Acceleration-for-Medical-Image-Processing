"""Create a simulated plane-wave RF sequence (stand-in for ADC / dataset output).

    python -m scripts.simulate_dataset --out data/processed/sim_sequence.npz --frames 12

Run it from the project folder. It is the very start of the pipeline: it makes the raw echo data
that ``scripts/run_pipeline.py`` then reads.

Words: *RF data* = raw echo recordings, not yet a picture. *Plane wave* = all of the probe's
elements (tiny speaker-microphones) fire so that one flat wavefront goes into the body.
*ADC* = the chip that, in a real scanner, turns the probe's voltages into numbers.
*Frame* = the data for one picture.
"""
import argparse
from pathlib import Path

import numpy as np

from scripts.common import simulate_sequence

# Options: where to save, how many frames, and the random-number seed (same seed = same data).
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/processed/sim_sequence.npz")
ap.add_argument("--frames", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
# Simulate moving pretend tissue (see simulate_sequence in scripts/common.py).
d = simulate_sequence(a.frames, seed=a.seed)
# Save all the arrays into one compressed .npz file, creating the folder if needed.
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.out, **{k: np.asarray(v) for k, v in d.items()})
# The printed shape of the recordings is (frames, angles, elements, samples).
print("saved", a.out, d["rf"].shape, d["rf"].dtype)
