"""Combine the pictures from several wave angles into one (compounding), the slow and simple way.

Where it sits in the pipeline: the beamforming step (working out where each echo came from). It calls
delay_and_sum.py once per angle. The fast version of the same job is torch_das.py.

A plane wave is one flat sound wave sent by the whole probe; its steering angle is how much it is tilted.
Each angle gives a rather blurry picture; averaging them gives a sharper, less noisy one.
"""
import numpy as np

from src.beamforming.delay_and_sum import beamform_single_angle


def coherent_compound(rf, X, Z, element_x, angles, fs=None, c=None, t0=0.0):
    """
    Coherently compound multiple plane-wave transmissions.

    "Coherently" means the pictures are averaged while they still wiggle up and down (keeping plus
    and minus signs), so true echoes add up and random ones partly cancel.

    Parameters
    ----------
    rf : ndarray
        RF data = raw echo recordings.
        Shape (n_angles, 1, n_channels, n_samples), or (n_angles, n_channels, n_samples).
        A channel is the recording of one element (tiny microphone in the probe); a sample is one number.

    X, Z : ndarray
        Position of every pixel (picture point) in metres, each of shape (nz, nx).

    element_x : ndarray
        Sideways position of each element in metres, shape (n_channels,).

    angles : ndarray
        Steering angles in degrees

    fs, c, t0 :
        Samples per second, speed of sound (m/s), and time of the first sample (s).

    Returns
    -------
    compound : ndarray
        Beamformed RF image, shape (nz, nx)
    """

    from src.config import FS, C
    # Use the project's standard values if none were given.
    fs = FS if fs is None else fs
    c = C if c is None else c
    nz, nx = X.shape

    # Running total of the pictures, starting at zero.
    compound = np.zeros((nz, nx), dtype=np.float32)     # shape (nz, nx)

    for i, angle in enumerate(angles):

        # The recordings for this angle, shape (n_channels, n_samples). The 4-D form has an unused axis.
        rf_angle = rf[i, 0] if rf.ndim == 4 else rf[i]

        # One picture from this angle alone.
        image = beamform_single_angle(
            rf_angle,
            X,
            Z,
            element_x,
            angle, fs=fs, c=c, t0=t0
        )

        compound += image

    # Total divided by the number of angles = average.
    compound /= len(angles)

    return compound