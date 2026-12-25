"""Make the grid of picture points (pixels) that the beamformer will fill in.

Where it sits in the pipeline: set up once, before beamforming (working out where each echo came from).
"""
import numpy as np


def create_grid(x_min=-0.015, x_max=0.015, z_min=0.005, z_max=0.060, nx=256, nz=512):
    """Cartesian image grid. Returns X, Z of shape (nz, nx)."""
    # "Cartesian" = ordinary straight rows and columns. All limits are in metres: x is sideways from the
    # middle of the probe, z is depth below it. nx = number of pixel columns, nz = number of pixel rows.
    # The values above are only defaults; callers can pass their own.
    x = np.linspace(x_min, x_max, nx)     # shape (nx,): evenly spaced sideways positions
    z = np.linspace(z_min, z_max, nz)     # shape (nz,): evenly spaced depths
    # meshgrid combines them into two tables: X[row, col] and Z[row, col] give each pixel's position.
    return np.meshgrid(x, z)
