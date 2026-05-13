""" 
Real-Time Radar Detection Pipeline for Automotive Perception

Author: Dr. Ing. Evans Baidoo
Copyright (c) 2026 

------------------------------------------------

This module implements an end-to-end radar signal processing pipeline
for automotive perception systems, closely aligned with industry practices.

The pipeline simulates multi-target FMCW radar data and processes it
through range, Doppler, and angle estimation stages, followed by adaptive
target detection and clutter suppression.

"""

import numpy as np

from angle_estimation import estimate_angle
from clutter_suppression import apply_mti_mean_canceller, apply_mti_2pulse_canceller
from plotting import (
    plot_range_profile,
    plot_power_vs_beat_frequency,
    plot_range_time_map,
    plot_velocity_spectrum,
    plot_main_maps,
    plot_cfar_detections,
    plot_angle_spectrum,
    show_all,
)

# -----------------------------
# CA-CFAR on Range-Doppler Map
# -----------------------------
def ca_cfar_2d(rd_map, guard_cells=2, training_cells=8, threshold_scale=5.0):
    """
    Simple 2D CA-CFAR detector.
    rd_map: linear magnitude or power map [doppler, range]
    """
    detections = np.zeros_like(rd_map, dtype=bool)
    num_doppler, num_range = rd_map.shape

    for d in range(training_cells + guard_cells, num_doppler - training_cells - guard_cells):
        for r in range(training_cells + guard_cells, num_range - training_cells - guard_cells):
            d_start = d - training_cells - guard_cells
            d_end = d + training_cells + guard_cells + 1
            r_start = r - training_cells - guard_cells
            r_end = r + training_cells + guard_cells + 1

            window = rd_map[d_start:d_end, r_start:r_end].copy()

            cut_d = training_cells + guard_cells
            cut_r = training_cells + guard_cells

            # Remove guard cells + cell-under-test from the noise estimate.
            window[
                cut_d - guard_cells : cut_d + guard_cells + 1,
                cut_r - guard_cells : cut_r + guard_cells + 1,
            ] = 0

            num_training_cells = window.size - (2 * guard_cells + 1) ** 2
            noise_level = np.sum(window) / num_training_cells
            threshold = noise_level * threshold_scale

            if rd_map[d, r] > threshold:
                detections[d, r] = True

    return detections


def compute_doppler_fft(range_fft_for_doppler, num_chirps, T_chirp, lambda_c):
    """Compute Doppler FFT and velocity bins."""
    doppler_window = np.hamming(num_chirps)[:, None, None]
    rd_cube = np.fft.fftshift(
        np.fft.fft(range_fft_for_doppler * doppler_window, axis=0),
        axes=0,
    )

    velocity_bins = np.fft.fftshift(
        np.fft.fftfreq(num_chirps, d=T_chirp)
    ) * lambda_c / 2

    return rd_cube, velocity_bins

# -----------------------------
# Main processing
# -----------------------------
def main():
    # -----------------------------
    # 1. Radar parameters
    # -----------------------------
    c = 3e8
    fc = 77e9
    lambda_c = c / fc

    bandwidth = 150e6
    T_chirp = 32e-6
    slope = bandwidth / T_chirp

    num_samples = 256
    num_chirps = 64
    num_tx, num_rx = 2, 4
    num_virtual_ant = num_tx * num_rx

    fs = num_samples / T_chirp
    range_resolution = c / (2 * bandwidth)

    # Switches
    use_mti = True
    angle_method = "beamforming"  # options: "fft" or "beamforming"

    targets = [
        {"r": 70, "v": 15, "angle": -20},
        {"r": 20, "v": -10, "angle": 10},
        {"r": 50, "v": 10, "angle": 40},
        # Optional static clutter example. MTI should strongly suppress this.
        {"r": 35, "v": 0, "angle": 0, "amplitude": 1.8},
    ]

    # -----------------------------
    # 2. Generate radar cube
    # Shape: [chirps, samples, antennas]
    # -----------------------------
    radar_cube = np.zeros((num_chirps, num_samples, num_virtual_ant), dtype=complex)

    t_fast = np.arange(num_samples) / fs

    for m in range(num_chirps):
        t_slow = m * T_chirp

        for tgt in targets:
            v = tgt["v"]
            R = tgt["r"] + v * t_slow
            theta = np.deg2rad(tgt["angle"])
            amplitude = tgt.get("amplitude", 1.0)

            tau = 2 * R / c
            fb = slope * tau
            fd = 2 * v / lambda_c

            range_phase = np.exp(1j * 2 * np.pi * fb * t_fast)
            doppler_phase = np.exp(1j * 2 * np.pi * fd * t_slow)

            ant_idx = np.arange(num_virtual_ant)
            spatial_phase = np.exp(1j * 2 * np.pi * 0.5 * ant_idx * np.sin(theta))

            radar_cube[m, :, :] += amplitude * range_phase[:, None] * doppler_phase * spatial_phase[None, :]

    noise_power = 0.15
    radar_cube += noise_power * (
        np.random.randn(*radar_cube.shape) + 1j * np.random.randn(*radar_cube.shape)
    )

    # -----------------------------
    # 3. Range FFT
    # -----------------------------
    range_window = np.hamming(num_samples)[None, :, None]
    range_fft = np.fft.fft(radar_cube * range_window, axis=1)

    num_range_bins = num_samples // 2
    range_fft = range_fft[:, :num_range_bins, :]

    range_bins = np.arange(num_range_bins) * range_resolution
    freq_bins_hz = np.fft.fftfreq(num_samples, d=1 / fs)[:num_range_bins]

    chirp_to_plot = 0
    ant_to_plot = 0

    range_profile = np.abs(range_fft[chirp_to_plot, :, ant_to_plot])
    range_profile_db = 20 * np.log10(range_profile / np.max(range_profile) + 1e-12)

    range_power = np.abs(range_fft[chirp_to_plot, :, ant_to_plot]) ** 2
    range_power_db = 10 * np.log10(range_power / np.max(range_power) + 1e-12)

    range_time_map = np.abs(range_fft[:, :, ant_to_plot])
    range_time_map_db = 20 * np.log10(range_time_map / np.max(range_time_map) + 1e-12)


    # -----------------------------
    # 4. MTI clutter suppression
    # -----------------------------
    mti_method = "2pulse"   # options: "mean", "2pulse", "none"

    if mti_method == "mean":
        range_fft_for_doppler = apply_mti_mean_canceller(range_fft)

    elif mti_method == "2pulse":
        range_fft_for_doppler = apply_mti_2pulse_canceller(range_fft)

    elif mti_method == "none":
        range_fft_for_doppler = range_fft

    else:
        raise ValueError("Invalid MTI method. Use 'mean', '2pulse', or 'none'.")
    
    # -----------------------------
    # 5.  Doppler FFT
    # -----------------------------
    rd_cube, velocity_bins = compute_doppler_fft(
        range_fft_for_doppler,
        num_chirps=num_chirps,
        T_chirp=T_chirp,
        lambda_c=lambda_c,
    )

    rd_map = np.abs(rd_cube[:, :, ant_to_plot])
    rd_map_db = 20 * np.log10(rd_map / np.max(rd_map) + 1e-12)

    rd_power = np.abs(rd_cube[:, :, ant_to_plot]) ** 2
    cfar_detections = ca_cfar_2d(
        rd_power,
        guard_cells=3,
        training_cells=10,
        threshold_scale=8.0,
    )

    # -----------------------------
    # 5. Angle estimation
    # -----------------------------
    angle_power, ra_map, angle_bins = estimate_angle(
        rd_cube,
        method=angle_method,
        num_angle_bins=128,
    )

    ra_map_db = 10 * np.log10(ra_map / np.max(ra_map) + 1e-12)

    doppler_idx, range_idx = np.unravel_index(np.argmax(rd_map), rd_map.shape)
    angle_spectrum = angle_power[doppler_idx, range_idx, :]
    angle_spectrum_db = 10 * np.log10(angle_spectrum / np.max(angle_spectrum) + 1e-12)

    # -----------------------------
    # 6. Plotting
    # -----------------------------
    target_range = 70
    range_idx_target = np.argmin(np.abs(range_bins - target_range))
    doppler_profile = np.abs(rd_cube[:, range_idx_target, ant_to_plot])
    doppler_profile_db = 20 * np.log10(doppler_profile / np.max(doppler_profile) + 1e-12)

    plot_range_profile(range_bins, range_profile_db, max_range=100)
    plot_power_vs_beat_frequency(freq_bins_hz, range_bins, range_power_db, max_range=100)
    plot_range_time_map(range_time_map_db, range_bins, num_chirps, max_range=100)
    plot_velocity_spectrum(velocity_bins, doppler_profile_db, target_range)
    plot_main_maps(
        t_fast=t_fast,
        raw_signal=radar_cube[0, :, ant_to_plot],
        rd_map_db=rd_map_db,
        ra_map_db=ra_map_db,
        range_bins=range_bins,
        velocity_bins=velocity_bins,
        angle_bins=angle_bins,
        max_range=100,
    )
    plot_cfar_detections(rd_map_db, range_bins, velocity_bins, cfar_detections, max_range=100)
    plot_angle_spectrum(angle_bins, angle_spectrum_db, angle_method=angle_method)

    show_all()
    print("*** Closing ***")


if __name__ == "__main__":
    main()
