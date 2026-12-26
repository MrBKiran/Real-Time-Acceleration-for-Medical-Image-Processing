"""Turn a beamformed image into grey levels (NumPy version, runs on the CPU, the ordinary processor).

Where it sits in the pipeline: right after beamforming (working out where each echo came from). The
beginner notebook uses this file; the fast pipeline uses torch_das.py and torch_ops.py for these steps.
"""
import numpy as np
from scipy.signal import hilbert


def envelope_detect(rf_image):
    """
    Compute RF envelope using Hilbert transform.
    """
    # The beamformed image still wiggles between plus and minus values going down. The envelope is the
    # strength of the echo ignoring that wiggle: the outline drawn over the peaks.
    # The Hilbert transform is the maths tool that finds it. axis=0 = work down each column (depth).
    # hilbert() returns complex numbers (two parts each) whose size is that outline.
    analytic = hilbert(rf_image, axis=0)
    envelope = np.abs(analytic)          # size of each complex number; same shape as rf_image
    return envelope

def log_compress(envelope, dynamic_range=60):
    # Echo strengths differ by a factor of thousands; taking a logarithm lets faint and strong ones both
    # be seen. dynamic_range = how wide a span is shown, in decibels (dB), a logarithmic ratio:
    # -20 dB is one tenth, -60 dB is one thousandth.

    # Scale so that the strongest echo in this image is 1.
    envelope = envelope / envelope.max()

    # Convert to dB (0 dB = strongest). The tiny 1e-12 avoids taking the logarithm of zero.
    image = 20 * np.log10(envelope + 1e-12)

    # Anything weaker than -dynamic_range (by default -60 dB) is raised to that floor.
    image = np.clip(image, -dynamic_range, 0)

    # Stretch to 0 (black) .. 1 (white). This grey picture is called B-mode ("brightness mode").
    image = (image + dynamic_range) / dynamic_range

    return image