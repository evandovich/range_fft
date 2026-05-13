"""

Real-Time Radar Detection Pipeline for Automotive Perception

Author: Dr. Ing. Evans Baidoo
Copyright (c) 2026 

Angle estimation module
Compute angle estimation based on method seleted.
1. Angular FFT 
2. Beamforming method

"""

import numpy as np
# -----------------------------
# Angle estimation
# -----------------------------
def angle_estimation_fft(rd_cube, num_angle_bins=128, antenna_spacing_over_lambda=0.5):
    """Angle estimation using angular FFT across the virtual antenna axis."""
    angle_cube = np.fft.fftshift(
        np.fft.fft(rd_cube, n=num_angle_bins, axis=2),
        axes=2,
    )

    angle_power = np.abs(angle_cube) ** 2

    spatial_freq = np.fft.fftshift(
        np.fft.fftfreq(num_angle_bins, d=antenna_spacing_over_lambda)
    )
    valid = np.abs(spatial_freq) <= 1
    angle_bins = np.rad2deg(np.arcsin(spatial_freq[valid]))

    angle_power = angle_power[:, :, valid]
    ra_map = np.mean(angle_power, axis=0)  # [range, angle]

    return angle_power, ra_map, angle_bins


def angle_estimation_beamforming(rd_cube, angle_grid_deg=None, antenna_spacing_over_lambda=0.5):
    """
    Conventional delay-and-sum beamforming over a scan-angle grid.

    scan one angle at a time, align antenna phases for that angle,
    sum the antennas, and look for the strongest response.
    """
    if angle_grid_deg is None:
        angle_grid_deg = np.linspace(-90, 90, 181)

    ant_idx = np.arange(rd_cube.shape[2])
    angle_power = np.zeros((rd_cube.shape[0], rd_cube.shape[1], len(angle_grid_deg)))

    for i, angle_deg in enumerate(angle_grid_deg):
        theta = np.deg2rad(angle_deg)
        steering = np.exp(1j * 2 * np.pi * antenna_spacing_over_lambda * ant_idx * np.sin(theta))

        # Matched spatial filter: combine antennas after phase alignment.
        beamformed = np.sum(rd_cube * np.conj(steering)[None, None, :], axis=2)
        angle_power[:, :, i] = np.abs(beamformed) ** 2

    ra_map = np.mean(angle_power, axis=0)  # [range, angle]
    return angle_power, ra_map, angle_grid_deg


def estimate_angle(rd_cube, method="fft", num_angle_bins=128):
    """Switch between angular FFT and beamforming."""
    method = method.lower()

    if method == "fft":
        return angle_estimation_fft(rd_cube, num_angle_bins=num_angle_bins)

    if method == "beamforming":
        return angle_estimation_beamforming(rd_cube)

    raise ValueError("angle_method must be either 'fft' or 'beamforming'")
