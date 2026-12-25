"""Open the recording files.

Where it sits in the pipeline: the very start. It reads RF data (the raw, unprocessed echo recordings; not
a picture yet) from disk, before beamforming (working out where each echo came from).

The files are MATLAB ".mat" files of version 7.3. Inside they use a format called HDF5, so the h5py
library is used to read them.
"""
import h5py
import numpy as np


def load_rf(filepath):
    """Load RF data from a MATLAB v7.3 file."""
    # "with" closes the file again automatically.
    with h5py.File(filepath, "r") as f:
        # Copy the array named USDATA into memory. For the project's recordings its shape is
        # (75 angles, 1 unused, 128 channels, 2944 samples). An angle is one tilt of the sent wave; a
        # channel is the recording from one element (tiny speaker-and-microphone); a sample is one number.
        return np.array(f["USDATA"])


def load_header(filepath):
    """Load the USHEADER dataset from a MATLAB v7.3 file."""
    # The "header" holds the settings of a recording, not the echoes themselves.
    # (scripts/convert_zenodo_mat.py reads its header with scipy's loadmat, not with this function.)
    with h5py.File(filepath, "r") as f:
        header = np.array(f["USHEADER"])

    return header