"""Where the probe's elements are, and when the sent wave reaches a point.

Where it sits in the pipeline: helper for beamforming (working out where each echo came from). The
simulator and the data converter use it too.

Positions used here: x runs sideways along the probe (0 = its middle), z runs down into the body
(0 = the probe face). Distances are in metres, times in seconds.
"""
import numpy as np

from src.config import PITCH, N_ELEMENTS


def element_positions(n_elements=N_ELEMENTS, pitch=PITCH):
    """x-position (m) of each transducer element, centred on x = 0."""
    # An element is one tiny speaker-and-microphone in the transducer (probe, the hand-held part), and
    # pitch is the spacing between neighbours. Number them 0, 1, 2, ..., shift so the middle is 0, then
    # multiply by the spacing to get metres. Result shape: (n_elements,).
    return (np.arange(n_elements) - (n_elements - 1) / 2) * pitch


def transmit_delay_plane_wave(X, Z, angle_deg, c=1540.0):
    """Plane-wave transmit time (s) to reach (X, Z).  Single source of truth for
    the sign convention shared by the simulator and every beamformer."""
    # A plane wave is one flat sound wave sent by the whole probe. angle_deg (the steering angle) says
    # how much it is tilted; c is the speed of sound (m/s). Time 0 = the wave crosses the point x=0, z=0.
    # The minus sign sets the convention: with a positive angle the wave reaches the positive-x side first.
    theta = np.deg2rad(-angle_deg)          # degrees -> radians, the unit that sin and cos expect
    # Distance the flat wave travels to reach the point, divided by its speed, gives the time.
    # X and Z can be single numbers or arrays of pixel (picture point) positions; same shape comes out.
    return (X * np.sin(theta) + Z * np.cos(theta)) / c
