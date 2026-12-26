"""Pick the scanner settings out of a recording's header.

Where it sits in the pipeline: right at the start. scripts/convert_zenodo_mat.py uses it to learn how the
RF data (the raw echo recordings) was captured, so later steps can use the same settings.

Words used: a probe (transducer) is the hand-held part; an element is one tiny speaker-and-microphone in
it; a plane wave is one flat sound wave sent by the whole row of elements; its steering angle is its tilt.
"""
import numpy as np


def parse_metadata(header):
    # header: what scipy's loadmat returns for a USHEADER .mat file. Result: a plain Python dictionary.
    # MATLAB keeps a "struct" (a bundle of named values) as a 1x1 table; [0, 0] takes its only entry.
    us = header["USHEADER"][0, 0]

    # MATLAB values arrive wrapped in arrays, even single numbers, so [0] or [0, 0] unwraps them.
    meta = {
        "system": str(us["system"][0]),                   # name of the scanner
        "transducer": str(us["transducer"][0]),           # name of the probe
        "signal_type": str(us["signalType"][0]),          # kind of signal that was stored
        "c": float(us["c"][0, 0]),                        # speed of sound (m/s)
        "fc": float(us["fc"][0, 0]),                      # center frequency of the sound wave (Hz)
        "fs": float(us["fs"][0, 0]),                      # sampling frequency: numbers recorded per second
        "pitch": float(us["pitch"][0, 0]),                # distance between neighbouring elements (m)
        "angles": np.squeeze(us["xmitAngles"]),           # steering angles; squeeze drops axes of size 1
    }
    # Not every header stores when each element fired: (angles, elements), in seconds.
    if "xmitDelay" in us.dtype.names:
        meta["xmit_delay"] = np.asarray(us["xmitDelay"], float)
    return meta