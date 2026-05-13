"""
Plotting utilities for the FMCW radar range/velocity/angle.

This file focuse only on visualization.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_range_profile(range_bins, range_profile_db, max_range=100):
    """Plot one-chirp range profile as normalized magnitude in dB."""
    plt.figure(figsize=(8, 5))
    plt.plot(range_bins, range_profile_db)
    plt.title("Range Profile from One Chirp")
    plt.xlabel("Range (m)")
    plt.ylabel("Normalized Magnitude (dB)")
    plt.grid(True)
    plt.xlim(0, max_range)
    plt.ylim(-60, 3)


def plot_power_vs_beat_frequency(freq_bins_hz, range_bins, range_power_db, max_range=100):
    """Plot power against beat frequency, with range shown on a second x-axis."""
    fig, ax_freq = plt.subplots(figsize=(9, 5))

    ax_freq.plot(freq_bins_hz / 1e6, range_power_db)
    ax_freq.set_title("Power vs Range from Beat Frequencies")
    ax_freq.set_xlabel("Beat Frequency (MHz)")
    ax_freq.set_ylabel("Power (dB)")
    ax_freq.grid(True)

    max_freq_mhz = np.interp(max_range, range_bins, freq_bins_hz / 1e6)
    ax_freq.set_xlim(0, max_freq_mhz)

    ax_range = ax_freq.twiny()
    ax_range.set_xlim(ax_freq.get_xlim())

    freq_ticks_mhz = ax_freq.get_xticks()
    range_ticks = np.interp(freq_ticks_mhz, freq_bins_hz / 1e6, range_bins)

    ax_range.set_xticks(freq_ticks_mhz)
    ax_range.set_xticklabels([f"{r:.0f}" for r in range_ticks])
    ax_range.set_xlabel("Range (m)")


def plot_range_time_map(range_time_map_db, range_bins, num_chirps, max_range=100):
    """Plot range energy over the chirp sequence."""
    plt.figure(figsize=(9, 5))
    plt.imshow(
        range_time_map_db,
        extent=[range_bins[0], range_bins[-1], 0, num_chirps - 1],
        aspect="auto",
        origin="lower",
        cmap="jet",
        vmin=-40,
        vmax=0,
    )
    plt.title("Range Profile Over Chirps")
    plt.xlabel("Range (m)")
    plt.ylabel("Chirp Index")
    plt.xlim(0, max_range)
    plt.colorbar(label="Magnitude (dB)")


def plot_velocity_spectrum(velocity_bins, doppler_profile_db, target_range):
    """Plot Doppler/velocity spectrum at one selected range bin."""
    plt.figure(figsize=(8, 5))
    plt.plot(velocity_bins, doppler_profile_db)
    plt.title(f"Velocity Spectrum at Range ≈ {target_range} m")
    plt.xlabel("Velocity (m/s)")
    plt.ylabel("Normalized Magnitude (dB)")
    plt.grid(True)
    plt.ylim(-60, 3)


def plot_main_maps(t_fast, raw_signal, rd_map_db, ra_map_db, range_bins, velocity_bins, angle_bins, max_range=100):
    """Plot raw beat signal, range-Doppler map, and range-angle map."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    ax1.plot(t_fast * 1e6, raw_signal.real)
    ax1.set_title("Raw Beat Signal")
    ax1.set_xlabel("Time (µs)")
    ax1.set_ylabel("Amplitude")

    ax2.imshow(
        rd_map_db,
        extent=[range_bins[0], range_bins[-1], velocity_bins[0], velocity_bins[-1]],
        aspect="auto",
        origin="lower",
        cmap="jet",
        vmin=-40,
        vmax=0,
    )
    ax2.set_title("Range-Doppler Map")
    ax2.set_xlabel("Range (m)")
    ax2.set_ylabel("Velocity (m/s)")
    ax2.set_xlim(0, max_range)

    ax3.imshow(
        ra_map_db,
        extent=[angle_bins[0], angle_bins[-1], range_bins[0], range_bins[-1]],
        aspect="auto",
        origin="lower",
        cmap="jet",
        vmin=-35,
        vmax=0,
    )
    ax3.set_title("Range-Angle Map")
    ax3.set_xlabel("Azimuth (deg)")
    ax3.set_ylabel("Range (m)")
    ax3.set_ylim(0, max_range)

    plt.tight_layout()


def plot_cfar_detections(rd_map_db, range_bins, velocity_bins, cfar_detections, max_range=100):
    """Plot CA-CFAR detections on top of the range-Doppler map."""
    det_doppler_idx, det_range_idx = np.where(cfar_detections)
    det_ranges = range_bins[det_range_idx]
    det_velocities = velocity_bins[det_doppler_idx]

    plt.figure(figsize=(9, 5))
    plt.imshow(
        rd_map_db,
        extent=[range_bins[0], range_bins[-1], velocity_bins[0], velocity_bins[-1]],
        aspect="auto",
        origin="lower",
        cmap="jet",
        vmin=-40,
        vmax=0,
    )
    plt.scatter(
        det_ranges,
        det_velocities,
        facecolors="none",
        edgecolors="white",
        s=80,
        linewidths=1.5,
        label="CA-CFAR detections",
    )
    plt.title("Range-Doppler Map with CA-CFAR Detections")
    plt.xlabel("Range (m)")
    plt.ylabel("Velocity (m/s)")
    plt.xlim(0, max_range)
    plt.colorbar(label="Magnitude (dB)")
    plt.legend()


def plot_angle_spectrum(angle_bins, angle_spectrum_db, angle_method):
    """Plot angle spectrum of the strongest range-Doppler target."""
    plt.figure(figsize=(8, 5))
    plt.plot(angle_bins, angle_spectrum_db)
    plt.title(f"Angle Spectrum of Strongest RD Target ({angle_method})")
    plt.xlabel("Azimuth (deg)")
    plt.ylabel("Normalized Power (dB)")
    plt.grid(True)
    plt.ylim(-40, 3)


def show_all():
    """Show all created figures."""
    plt.show()
