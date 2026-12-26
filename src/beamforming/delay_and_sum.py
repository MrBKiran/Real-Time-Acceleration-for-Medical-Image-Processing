"""Delay-and-sum (DAS) beamforming, written to be easy to read. Start here.

Where it sits in the pipeline: the main step. RF data (raw echo recordings) goes in, a picture comes out.
The pipeline itself runs the fast version of the same idea, torch_das.py.

The idea: the picture is a grid of pixels (points). For each pixel ask: "if something were here, when
would each element hear its echo?" (an element is one tiny speaker-and-microphone in the probe). Pick
that moment's value from every element's recording and add them up. If something really is there, the
values line up and the sum is large; if not, they tend to cancel.
"""
import numpy as np

from src.config import C, FS, F_NUMBER
from src.beamforming.geometry import transmit_delay_plane_wave

# A "delay" is a travel time in seconds. The echo trip has two parts: down (transmit) and back (receive).

# Down: time for the sent plane wave (one flat sound wave from the whole probe), tilted by angle_deg,
# to reach each pixel. X, Z = pixel positions in metres, each (nz, nx); c = speed of sound (m/s).
def transmit_delay(X, Z, angle_deg, c=C):
    return transmit_delay_plane_wave(X, Z, angle_deg, c)


# Back: time for an echo to travel from each pixel to each element (all elements are at depth z = 0).
# Straight-line distance (Pythagoras) divided by speed. "[..., None]" adds an axis so that every pixel is
# paired with every element: result shape (nz, nx, n_elements).
def receive_delay(X, Z, element_x, c=C):
    return np.sqrt(
        (X[..., None]-element_x)**2 +
        Z[..., None]**2
    )/c


def beamform_single_angle(rf, X, Z, element_x, angle_deg, fs=FS, c=C, t0=0.0):
    """NumPy reference (slow, easy to read). The fast path is TorchDAS."""
    # Makes one picture from one wave angle. rf has shape (n_channels, n_samples): one row of numbers per
    # element (a "channel"), one number ("sample") every 1/fs seconds. t0 = time of the first sample.

    # Down-trip time for every pixel, shape (nz, nx).
    tx = transmit_delay(X, Z, angle_deg, c)

    # Back-trip time for every pixel and element, shape (nz, nx, n_channels).
    rx = receive_delay(X, Z, element_x, c)

    # Total time until each element hears the echo from each pixel, shape (nz, nx, n_channels).
    total_delay = tx[..., None] + rx

    # Turn that time into a position in the recording. It is usually not a whole number.
    sample = (total_delay - t0) * fs

    # Interpolation: the wanted moment falls between two recorded samples, idx0 (before) and idx1 (after).
    idx0 = np.floor(sample).astype(np.int32)
    idx1 = idx0 + 1

    # How far it is from idx0 towards idx1 (0 to 1). All three arrays: (nz, nx, n_channels).
    weight = sample - idx0

    nz, nx = X.shape
    n_samples = rf.shape[1]

    image = np.zeros((nz, nx), dtype=np.float32)     # shape (nz, nx): the picture being built up
    
    # Apodisation = trusting some elements more than others, to reduce false echoes. Here a Hann window
    # (a smooth hump) over the probe: middle elements count most, the two end ones count zero.
    weights = np.hanning(rf.shape[0]).astype(np.float32)     # shape (n_channels,)
    
    # Aperture = the group of elements actually used for a pixel. Its size follows the f-number
    # (depth / width of the group): shallow pixels use few elements, deep pixels use more.
    min_aperture = 16 * (element_x[1] - element_x[0])   # 16 element spacings (on each side, see below)

    # Despite the name, this is HALF the width: how far to each side of the pixel elements are used.
    # Shape (nz, nx).
    aperture_width = np.maximum(
        Z / (2 * F_NUMBER),
        min_aperture
    )

    # Go through the elements one at a time and add each one's contribution to every pixel.
    for ch in range(rf.shape[0]):
        
        # Which pixels have both needed samples inside the recording? True/False table (nz, nx).
        valid = (idx0[:, :, ch] >= 0) & (idx1[:, :, ch] < n_samples)

        # Which pixels are close enough sideways to use this element?
        aperture = np.abs(X - element_x[ch]) < aperture_width

        valid &= aperture

        # This element's contribution, shape (nz, nx); stays 0 for pixels that do not use it.
        tmp = np.zeros((nz, nx), dtype=np.float32)

        # Fetch the sample just before and just after the arrival time (only for the usable pixels).
        s0 = rf[ch, idx0[:, :, ch][valid]]
        s1 = rf[ch, idx1[:, :, ch][valid]]

        # Blend the two: the closer the arrival time is to a sample, the more that sample counts.
        tmp[valid] = (
            (1 - weight[:, :, ch][valid]) * s0
            + weight[:, :, ch][valid] * s1
            )

        # Add it in, scaled by how much this element is trusted.
        image += weights[ch] * tmp

    # Divide by the total of all element weights (including elements that a pixel skipped).
    image /= np.sum(weights)

    return image