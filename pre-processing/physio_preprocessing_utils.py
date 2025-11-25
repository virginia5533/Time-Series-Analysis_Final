import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.ndimage import gaussian_filter1d



def bandpass_filter(signal, lowcut=0.5, highcut=40, fs=250, order=4):
    """Bandpass filter for ECG (Goldberger et al., HRV standards)."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)


def smooth_gsr(signal, sigma=3):
    """GSR smoothing (Healey & Picard, Wijsman et al.)."""
    return gaussian_filter1d(signal, sigma=sigma)


def detect_gsr_artifacts(signal, z_thresh=4):
    """Simple artifact flagging."""
    z = (signal - np.mean(signal)) / np.std(signal)
    return np.abs(z) > z_thresh



def synchronize_and_interpolate(df, fs=250):
    """
    - Assumes df has timestamps
    - Resamples uniformly to fs
    - Linearly interpolates missing values
    """
    df = df.set_index("timestamp")
    df = df.resample(f"{int(1000 / fs)}L").mean()  # milliseconds
    df = df.interpolate(method="linear").ffill().bfill()
    return df



def extract_hrv(filtered_ecg, fs=250):
    """Returns HR (bpm) and RR intervals."""
    # R-peaks
    peaks, _ = find_peaks(filtered_ecg, distance=0.25 * fs, prominence=0.4)
    rr = np.diff(peaks) / fs  # seconds

    hr = 60 / rr if len(rr) > 0 else np.array([])

    return peaks, rr, hr



def normalize_by_baseline(signal, baseline_mask):
    """Subtract participant-specific pre-exam baseline."""
    baseline_mean = np.mean(signal[baseline_mask])
    return signal - baseline_mean

