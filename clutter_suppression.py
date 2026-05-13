
"""
Real-Time Radar Detection Pipeline for Automotive Perception

Author: Dr. Ing. Evans Baidoo
Copyright (c) 2026 

MTI clutter suppression module

Methods:
1. Mean cancellation (MTI)
2. 2-pulse canceller (classic MTI filter)

"""
import numpy as np


def apply_mti_mean_canceller(range_fft):
    """
    Moving Target Indicator using mean cancellation across chirps.
    
    - Static clutter has almost the same phase/amplitude from chirp to chirp.
    - Moving targets change phase across chirps.
    - Subtracting the slow-time mean suppresses static or near-static clutter.

    Input/output shape: [chirps, range_bins, antennas]
    """
    slow_time_mean = np.mean(range_fft, axis=0, keepdims=True)
    return range_fft - slow_time_mean


def apply_mti_2pulse_canceller(range_fft):
    """
    2-pulse MTI canceller.

    Purpose:
    Suppresses stationary / near-zero Doppler clutter by subtracting
    consecutive chirps.

    Input shape:
        range_fft: [num_chirps, num_range_bins, num_antennas]

    Output shape:
        same as range_fft
    """

    mti_range_fft = np.zeros_like(range_fft, dtype=complex)

    # y[m] = x[m] - x[m-1]
    mti_range_fft[1:, :, :] = range_fft[1:, :, :] - range_fft[:-1, :, :]

    # First chirp has no previous chirp, so keep it as zero
    mti_range_fft[0, :, :] = 0

    return mti_range_fft