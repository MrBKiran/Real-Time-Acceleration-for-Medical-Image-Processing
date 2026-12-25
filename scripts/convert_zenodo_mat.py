"""Convert Zenodo 7986407 (75-angle plane-wave recordings) into the .npz file the pipeline reads.

    python -m scripts.convert_zenodo_mat \
        --glob "data/raw/zenodo_7986407/CIRS073_RUMC/**/USDATA_*.mat" \
        --header data/raw/zenodo_7986407/CIRS073_RUMC/USHEADER_20210624112712S.mat \
        --n-angles 5 --out data/processed/zenodo.npz

Use the header that belongs to the recordings; for CIRS073 that is the file ending in "S"
(the other one is HDF5, which scipy cannot open).

WHY THE ALIGNMENT STEP: on the scanner, sample 0 is time zero of the firing delays stored in the
header.  Those delays are counted over the whole 256-element probe (only the middle 128 are
recorded), so a tilted wave crosses the probe's centre later than sample 0, and how much later
depends on the angle.  Our beamformer measures time from the centre crossing, so every angle is
shifted by its own delay.  Checked on the CIRS040GSE phantom: with this shift, the header's speed
of sound and no extra offset, the round cyst and the speckle come out clean.
shortcut: the pulse and lens delay (under about 0.5 us, a few tenths of a mm in depth) is not
corrected; calibrate --t0 against a wire target if depth measurements matter.

IN PLAIN WORDS: Zenodo is a public website for sharing research data. This script is run once, before the
pipeline, to turn its MATLAB recording files into one NumPy file.
Words used: probe = the hand-held part of the scanner; element = one tiny speaker-and-microphone in it;
channel = the recording of one element; sample = one recorded number; plane wave = one flat sound wave
sent by the whole row of elements; steering angle = how much that wave is tilted; header = a file holding
the scanner settings; phantom = a test block with objects at known places; FFT = fast Fourier transform,
which rewrites a signal as a mix of pure wiggles of different frequencies.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from src.beamforming.geometry import element_positions
from src.io.loader import load_rf
from src.io.metadata import parse_metadata


def steering_from_delays(delays, element_x, c):
    """Per-element firing delays (angles, elements) -> (angle in deg, delay at probe centre in s).

    A flat wavefront fires the elements with delay = centre_delay + x * sin(theta) / c,
    so a straight-line fit gives both numbers.  The sign of the returned angle follows
    the convention of ``transmit_delay_plane_wave``.
    """
    # To tilt a wave, the scanner fires the elements one slightly after another. This works backwards from
    # those firing times to the tilt. element_x: element positions (m); c: speed of sound (m/s).
    # polyfit fits a straight line, delay = slope * x + centre, separately for each angle.
    # Both results have shape (angles,).
    slope, centre = np.polyfit(element_x, np.asarray(delays, float).T, 1)
    # slope = sin(theta) / c, so theta = arcsin(slope * c). rad2deg turns it into degrees.
    return -np.rad2deg(np.arcsin(slope * c)), centre


def align(rf, centre_delay, fs):
    """Shift each angle so that sample n means time n/fs after the wave crossed the centre.

    rf: (angles, channels, samples).  The shift is done with the FFT so that fractions of a
    sample are exact; zero padding stops the start of the record wrapping onto the end.
    """
    n = rf.shape[-1]                                          # samples per channel
    pad = n + 256                                             # work on a record with 256 extra zeros
    f = np.fft.rfftfreq(pad)                                  # cycles per sample
    shift = np.asarray(centre_delay) * fs                     # samples, one per angle
    # Moving a signal in time = turning each of its frequencies by an angle proportional to that frequency.
    # These are the turns, shape (angles, 1, frequencies); the 1 applies the same turn to all channels.
    phase = np.exp(2j * np.pi * f * shift[:, None])[:, None, :]
    # To frequencies (rfft), apply the turns, back again (irfft), keep the first n samples. This moves
    # every recording earlier by "shift" samples. Result has the same shape as rf.
    return np.fft.irfft(np.fft.rfft(rf, pad) * phase, pad)[..., :n].astype(np.float32)


def main(argv=None):
    # The options that can be typed after the script name:
    #   --glob       pattern that matches the recording files    --header   the settings file
    #   --n-angles   how many of the wave angles to keep         --t0       extra time offset (s)
    #   --max-files  most recordings to use                      --out      file to write
    #   --x-lim, --z-lim   area of the final picture in metres: sideways, and depth
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--header", required=True)
    ap.add_argument("--n-angles", type=int, default=5)
    ap.add_argument("--t0", type=float, default=0.0, help="extra constant time offset (s), same for all angles")
    ap.add_argument("--tgc", type=float, default=0.5,
                    help="how strongly the scanned material absorbs sound (dB per cm per MHz); 0 = no depth boost")
    ap.add_argument("--max-files", type=int, default=64)
    ap.add_argument("--out", default="data/processed/zenodo.npz")
    ap.add_argument("--x-lim", type=float, nargs=2, default=(-0.0125, 0.0125))
    ap.add_argument("--z-lim", type=float, nargs=2, default=(0.005, 0.050))
    a = ap.parse_args(argv)

    # Read the scanner settings.
    meta = parse_metadata(loadmat(glob.glob(a.header)[0]))
    n_all = len(meta["angles"])                  # how many angles each recording contains
    # Choose which angles to keep, spread evenly from first to last (just the middle one if only one).
    sel = np.round(np.linspace(0, n_all - 1, a.n_angles)).astype(int) if a.n_angles > 1 else np.array([n_all // 2])
    ex = element_positions(meta["xmit_delay"].shape[1], meta["pitch"])     # (elements,), metres
    # For each chosen angle: its tilt in degrees, and when the wave crossed the probe's centre (s).
    angles, centre = steering_from_delays(meta["xmit_delay"][sel], ex, meta["c"])

    # Find the recording files ("**" in the pattern also searches inside sub-folders).
    files = sorted(glob.glob(a.glob, recursive=True))
    if not files:
        raise SystemExit(f"no files match {a.glob}")
    if len(files) > a.max_files:                              # spread the picks over all folders
        files = [files[i] for i in np.round(np.linspace(0, len(files) - 1, a.max_files)).astype(int)]
    # For each file: read it, keep the chosen angles and drop the unused second axis ([sel, 0]), convert
    # to 32-bit decimals and shift in time. RF data = raw echo recordings. Each file becomes one frame
    # (one picture's worth of data). Shape: (files, angles, channels, samples).
    rf = np.stack([align(load_rf(f)[sel, 0].astype(np.float32), centre, meta["fs"]) for f in files])

    # Save everything the pipeline needs into one compressed NumPy (.npz) file: the recordings and the
    # settings. step=0.0 = no known movement between frames (run_pipeline.py only scores lumps if > 0).
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # tgc: the depth boost the beamformer applies, in dB per cm. The sound goes down and back up
    # (x 2) and absorption grows with frequency (x MHz).
    np.savez_compressed(a.out, rf=rf, angles=angles, t0=a.t0, fs=meta["fs"], fc=meta["fc"],
                        tgc=a.tgc * 2 * meta["fc"] / 1e6,
                        c=meta["c"], pitch=meta["pitch"], n_el=rf.shape[2], step=0.0,
                        x_lim=a.x_lim, z_lim=a.z_lim,
                        labels=np.array([Path(f).parent.name for f in files]))   # folder name = phantom type
    print("saved", a.out, rf.shape, "angles", np.round(angles, 2), "from", len(files), "files")


if __name__ == "__main__":
    main()
