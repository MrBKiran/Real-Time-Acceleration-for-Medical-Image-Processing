"""Shared numbers that describe the scanner and its recordings.

Where it sits in the pipeline: underneath all of it. Other parts, such as the beamformer (the step that
turns echo recordings into a picture), can import these values. Some files (for example
scripts/common.py) keep their own copies of a few of them, so a change here does not reach those copies.
"""
import numpy as np

# Physical constants
# Ultrasound = sound too high to hear. Hz (hertz) = times per second; 1e6 Hz = 1 MHz = a million per second.
C = 1540.0                 # Speed of sound (m/s), the usual value for soft body tissue
FS = 31.25e6               # Sampling frequency (Hz): how many numbers are recorded per second
FC = 7.813e6               # Center frequency (Hz): how fast the sent sound wave wiggles
# f-number = depth / width of the group of elements used for a pixel (picture point). 1.5 means a pixel
# 30 mm deep uses a group about 20 mm wide.
F_NUMBER = 1.5

# Probe geometry
# The probe (transducer) is the hand-held part. An element is one tiny speaker-and-microphone inside it.
PITCH = 195.3e-6           # Element spacing (m): centre-to-centre distance of neighbouring elements
N_ELEMENTS = 128           # Number of elements, side by side in a straight line

# Acquisition (= making one recording)
# A plane wave is one flat sound wave made by the whole row of elements together.
N_ANGLES = 75              # How many differently tilted plane waves are fired
N_SAMPLES = 2944           # How many samples (recorded numbers) each element stores for each wave

# Steering angles (degrees): the tilt of each plane wave; 0 = straight down
ANGLES_DEG = np.linspace(-16.0, 16.0, N_ANGLES)   # shape (N_ANGLES,), evenly spaced from -16 to +16

# Steering angles (radians): the same angles in the unit that sin and cos expect
ANGLES_RAD = np.deg2rad(ANGLES_DEG)               # shape (N_ANGLES,)