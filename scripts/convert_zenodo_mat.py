"""Convert Zenodo 7986407 (75-angle plane-wave recordings) into the .npz file the pipeline reads.

    python -m scripts.convert_zenodo_mat \
        --glob "data/raw/zenodo_7986407/CIRS073_RUMC/**/USDATA_*.mat" \
        --header data/raw/zenodo_7986407/CIRS073_RUMC/USHEADER_20210624112712S.mat \
        --n-angles 11 --out data/processed/zenodo.npz

Use the header that belongs to the recordings; for CIRS073 that is the file ending in "S"
(the other one is HDF5, which scipy cannot open).

TIMING: the beamformer must know t0, the time of the first recorded sample counted from the moment
the flat wave crosses the middle of the probe. It is different for every tilt. Three ways to get it:

  * from the header (default when the header stores the firing delays). Sample 0 is time zero of
    those delays, and they are counted over the whole 256-element probe (only the middle 128 are
    recorded). A straight-line fit through each angle's delays gives the tilt and the moment the wave
    crossed the middle. Checked on the CIRS040GSE phantom: the round cyst comes out clean.
  * --t0 auto (default when the header has no delays): guesses t0 by "autofocus", trying many values
    and keeping the one where the pictures from different angles agree best
    (src/beamforming/autofocus.py). Works on simulated data. On the real recordings here it FAILED
    badly (cyst contrast CNR 0.18 against 3.19 from the header), so do not prefer it to the header.
    The reason: it assumes the delays are counted over the recorded elements only (or not at all).
  * --t0 <seconds>: an extra offset on top of the header timing, or, without header delays, the system
    offset for the convention chosen with --tx-ref.

shortcut: the pulse and lens delay (under about 0.5 us, a few tenths of a mm in depth) is not
corrected; calibrate --t0 against a wire target if depth measurements matter.

IN PLAIN WORDS: Zenodo is a public website for sharing research data. This script is run once, before the
pipeline, to turn its MATLAB recording files into one NumPy file.
Words used: probe = the hand-held part of the scanner; element = one tiny speaker-and-microphone in it;
channel = the recording of one element; sample = one recorded number; plane wave = one flat sound wave
sent by the whole row of elements; steering angle = how much that wave is tilted; header = a file holding
the scanner settings; phantom = a test block with objects at known places.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from src.beamforming.autofocus import CONVENTIONS, estimate_t0, per_angle_t0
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


def main(argv=None):
    # The options that can be typed after the script name:
    #   --glob       pattern that matches the recording files    --header   the settings file
    #   --n-angles   how many of the wave angles to keep         --t0       see "TIMING" above
    #   --max-files  most recordings to use                      --out      file to write
    #   --x-lim, --z-lim   area of the final picture in metres: sideways, and depth
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--header", required=True)
    ap.add_argument("--n-angles", type=int, default=5)
    ap.add_argument("--t0", default=None, help="'header', 'auto' (autofocus) or seconds; default: header if it can")
    ap.add_argument("--tx-ref", choices=CONVENTIONS + ("auto",), default="auto",
                    help="what time 0 means on the scanner, when not taken from the header's delays")
    ap.add_argument("--est-angles", type=int, default=9, help="angles used by the autofocus")
    ap.add_argument("--tgc", type=float, default=0.5,
                    help="how strongly the scanned material absorbs sound (dB per cm per MHz); 0 = no depth boost")
    ap.add_argument("--max-files", type=int, default=64)
    ap.add_argument("--out", default="data/processed/zenodo.npz")
    ap.add_argument("--x-lim", type=float, nargs=2, default=(-0.0125, 0.0125))
    ap.add_argument("--z-lim", type=float, nargs=2, default=(0.005, 0.050))
    a = ap.parse_args(argv)

    # ---------- the scanner settings ----------
    headers = glob.glob(a.header)
    if not headers:
        raise SystemExit(f"no header file matches {a.header!r}")
    meta = parse_metadata(loadmat(headers[0]))
    delays = meta.get("xmit_delay")          # (angles, elements): when each element fired, if stored
    if delays is not None:
        # The tilt and the wave's arrival at the middle of the probe, from the delays. The header's own
        # angle list has the opposite sign on these recordings, so it is not used.
        angles, centre = steering_from_delays(delays, element_positions(delays.shape[1], meta["pitch"]), meta["c"])
    else:
        angles = np.asarray(meta["angles"], float).ravel()
        if np.abs(angles).max() < 1.0:       # the header stores radians
            angles = np.rad2deg(angles)
    mode = a.t0 or ("header" if delays is not None else "auto")
    if mode == "header" and delays is None:
        raise SystemExit("the header stores no firing delays (xmitDelay); use --t0 auto or a number")

    # ---------- the recordings ----------
    # "**" in the pattern also searches inside sub-folders.
    files = sorted(glob.glob(a.glob, recursive=True))
    if not files:
        raise SystemExit(f"no RF file matches {a.glob!r}")
    if len(files) > a.max_files:                              # spread the picks over all folders
        files = [files[i] for i in np.round(np.linspace(0, len(files) - 1, a.max_files)).astype(int)]

    # One recording is (angles, channels, samples); some files have an extra axis of size 1.
    def read(f):
        r = load_rf(f)
        return r[:, 0] if r.ndim == 4 else r

    first = read(files[0])
    if first.shape[0] != len(angles):
        raise SystemExit(f"RF has {first.shape[0]} angles but the header lists {len(angles)}; "
                         f"check the array orientation (got shape {first.shape})")
    n_el = first.shape[1]                                     # channels recorded
    ex = element_positions(n_el, meta["pitch"])               # their positions (m)
    # Choose which angles to keep, spread evenly from first to last (just the middle one if only one).
    sel = (np.round(np.linspace(0, len(angles) - 1, a.n_angles)).astype(int)
           if a.n_angles > 1 else np.array([len(angles) // 2]))

    # ---------- timing: one t0 per kept angle ----------
    info = {"header": {k: v for k, v in meta.items() if k != "xmit_delay"} | {"angles": angles.tolist()},
            "files": len(files)}
    if mode == "header":
        t0_sys, conv = 0.0, "header"
    elif mode == "auto":
        est_sel = np.round(np.linspace(0, len(angles) - 1, min(a.est_angles, len(angles)))).astype(int)
        convs = CONVENTIONS if a.tx_ref == "auto" else (a.tx_ref,)
        zl = (max(a.z_lim[0], 0.008), min(a.z_lim[1], 0.045))
        print(f"estimating t0 by autofocus on {files[0]} ({len(est_sel)} angles, conventions {convs}) ...")
        print("  note: autofocus failed on the real recordings it was tried on; prefer header delays.")
        est = estimate_t0(first[est_sel].astype(np.float32), ex, angles[est_sel], meta["fs"], meta["c"], meta["fc"],
                          x_lim=(-0.01, 0.01), z_lim=zl, conventions=convs)
        t0_sys, conv = est["t0"], est["convention"]
        info["t0_estimate"] = {k: v for k, v in est.items() if k != "scans"} | {
            "coherence_by_convention": {k: v["coherence"] for k, v in est["scans"].items()}}
        print(f"  -> t0 = {t0_sys * 1e6:+.3f} us, convention = {conv}, coherence = {est['coherence']:.3f}")
    else:
        t0_sys = float(mode)
        conv = "header" if delays is not None and a.tx_ref == "auto" else (
            "center" if a.tx_ref == "auto" else a.tx_ref)
    # Header timing: sample 0 is `centre` seconds BEFORE the wave crosses the middle, hence the minus.
    t0 = t0_sys - centre[sel] if conv == "header" else per_angle_t0(t0_sys, ex, angles[sel], meta["c"], conv)

    # Each file becomes one frame (one picture's worth of data): (files, angles, channels, samples).
    # RF data = raw echo recordings.
    rf = np.stack([read(f)[sel].astype(np.float32) for f in files])

    # Save everything the pipeline needs into one compressed NumPy (.npz) file: the recordings and the
    # settings. step=0.0 = no known movement between frames (run_pipeline.py only scores lumps if > 0).
    # tgc: the depth boost the beamformer applies, in dB per cm. The sound goes down and back up
    # (x 2) and absorption grows with frequency (x MHz).
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, rf=rf, angles=angles[sel], t0=t0, t0_system=t0_sys, t0_convention=conv,
                        fs=meta["fs"], fc=meta["fc"], tgc=a.tgc * 2 * meta["fc"] / 1e6,
                        c=meta["c"], pitch=meta["pitch"], n_el=n_el, step=0.0,
                        x_lim=a.x_lim, z_lim=a.z_lim,
                        labels=np.array([Path(f).parent.name for f in files]))   # folder name = phantom type
    # A small text file next to it, recording how the timing was obtained.
    Path(a.out).with_name(Path(a.out).stem + "_conversion.json").write_text(
        json.dumps(info | {"t0_system": t0_sys, "t0_convention": conv, "angles_used": angles[sel].tolist()},
                   indent=1, default=str))
    print("saved", a.out, rf.shape, f"timing: {conv}", "angles", np.round(angles[sel], 2), "from", len(files), "files")


if __name__ == "__main__":
    main()
