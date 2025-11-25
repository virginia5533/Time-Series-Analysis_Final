import os
from pathlib import Path

from physio_preprocessing_utils import *
import numpy as np
import pandas as pd

base_path = Path("C:/Users/vgvau/Documents/Time-Series-Analysis/3tests/Data")

def sliding_windows(df, window_size=30, step=5, fs=250):
    """
    Returns list of windowed feature dictionaries.
    window_size and step are in seconds.
    """
    samples_per_win = int(window_size * fs)
    step_samples = int(step * fs)

    features = []

    for start in range(0, len(df) - samples_per_win, step_samples):
        end = start + samples_per_win
        window = df.iloc[start:end]

        features.append({
            "start_time": window.index[0],
            "end_time": window.index[-1],
            "mean_hr": window.hr.mean() if "hr" in window else None,
            "std_hr": window.hr.std() if "hr" in window else None,
            "mean_gsr": window.gsr.mean() if "gsr" in window else None,
            "gsr_derivative": np.gradient(window.gsr).mean() if "gsr" in window else None
        })

    return pd.DataFrame(features)

def label_by_duration(df, durations):


    df = df.copy()
    df["phase"] = "unknown"

    current_start = df.index[0]
    for phase, minutes in durations.items():
        end_time = current_start + pd.Timedelta(minutes=minutes)
        df.loc[(df.index >= current_start) & (df.index < end_time), "phase"] = phase
        current_start = end_time

    return df



def label_exam_phases(df, exam_times):
    """
    exam_times = {
        "pre":   (start, end),
        "mid":   (start, end),
        "final": (start, end)
    }
    """
    df["phase"] = "unknown"

    for phase, (t1, t2) in exam_times.items():
        df.loc[(df.timestamp >= t1) & (df.timestamp <= t2), "phase"] = phase

    return df

def preprocess_pipeline(record, fs_hr=250, fs_eda=32, exam_times=None):
    processed = {}

    # -----------------------------------------------------------
    # HR / ECG PROCESSING
    # -----------------------------------------------------------
    if "HR_df" in record and record["HR_df"] is not None:
        print("Processing HR/ECG...")

        hr_df = record["HR_df"].copy()

        print("  - Synchronizing/interpolating HR...")
        hr_df = synchronize_and_interpolate(hr_df, fs_hr)

        # Exam phase labeling (if provided)
        if exam_times:
            print("  - Labeling phases for HR...")
            hr_df = label_exam_phases(hr_df, exam_times)

            print("  - Baseline normalization for HR...")
            baseline_mask = hr_df["phase"] == "pre"
            hr_df["hr"] = normalize_by_baseline(hr_df["hr"].values, baseline_mask)

        processed["HR_processed"] = hr_df

    else:
        processed["HR_processed"] = None


    # -----------------------------------------------------------
    # EDA / GSR PROCESSING
    # -----------------------------------------------------------
    if "EDA_df" in record and record["EDA_df"] is not None:
        print("Processing EDA/GSR...")

        eda_df = record["EDA_df"].copy()

        print("  - Synchronizing/interpolating EDA...")
        eda_df = synchronize_and_interpolate(eda_df, fs_eda)

        print("  - Smoothing GSR...")
        eda_df["gsr_smooth"] = smooth_gsr(eda_df["eda"].values)

        print("  - Artifact detection...")
        eda_df["gsr_artifact"] = detect_gsr_artifacts(eda_df["gsr_smooth"].values)

        eda_df["gsr"] = eda_df["gsr_smooth"]

        if exam_times:
            print("  - Labeling phases for EDA...")
            eda_df = label_exam_phases(eda_df, exam_times)

            print("  - Baseline normalization for EDA...")
            baseline_mask = eda_df["phase"] == "pre"
            eda_df["gsr"] = normalize_by_baseline(eda_df["gsr"].values, baseline_mask)

        processed["EDA_processed"] = eda_df

    else:
        processed["EDA_processed"] = None


    # -----------------------------------------------------------
    # RETURN FULL PROCESSED RECORD
    # -----------------------------------------------------------
    return processed


def load_empatica_timeseries(path, signal_name):
    raw = pd.read_csv(path, header=None)

    start_unix = float(raw.iloc[0, 0])
    fs = float(raw.iloc[1, 0])

    values = raw.iloc[2:, 0].astype(float).reset_index(drop=True)  # index 0..len-1
    timestamps = pd.to_datetime(start_unix + np.arange(len(values)) / fs, unit='s', utc=True)

    df = pd.DataFrame({signal_name: values, "timestamp": timestamps})
    df.index.name = "timestamp"
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df["timestamp"], unit='s', utc=True)

    return df, fs

from concurrent.futures import ProcessPoolExecutor

def process_record(record):
    # Preprocess HR & EDA
    processed = preprocess_pipeline(record)

    hr_clean = processed.get("HR_processed")
    eda_clean = processed.get("EDA_processed")

    # Determine durations
    if 'Midterm' in record["exam"]:
        durations = {"pre": 20, "mid": 20, "final": 20}
    else:
        durations = {"pre": 30, "mid": 30, "final": 30}

    if hr_clean is not None:
        hr_clean = label_by_duration(hr_clean, durations)
    if eda_clean is not None:
        eda_clean = label_by_duration(eda_clean, durations)

    # Output directory
    out_dir = f"Output/{record['student']}/{record['exam']}"
    os.makedirs(out_dir, exist_ok=True)

    # Save cleaned HR
    if hr_clean is not None:
        hr_clean.to_csv(f"{out_dir}/cleaned_hr.csv", index=True)
        hr_windows = sliding_windows(hr_clean, window_size=30, step=5, fs=record["fs_hr"])
        hr_windows.to_csv(f"{out_dir}/hr_window_features.csv", index=True)

    # Save cleaned EDA
    if eda_clean is not None:
        eda_clean.to_csv(f"{out_dir}/cleaned_eda.csv", index=True)
        eda_windows = sliding_windows(eda_clean, window_size=30, step=5, fs=record["fs_eda"])
        eda_windows.to_csv(f"{out_dir}/eda_window_features.csv", index=True)

    return f"{record['student']} - {record['exam']} done"



if __name__ == "__main__":
    records = []

    # -----------------------------------------------------------
    # LOAD ALL RECORDS
    # -----------------------------------------------------------
    for root, dirs, files in os.walk(base_path):
        if "HR.csv" in files or "EDA.csv" in files:
            record = {}

            # HR
            if "HR.csv" in files:
                hr_path = os.path.join(root, "HR.csv")
                hr_df, fs_hr = load_empatica_timeseries(hr_path, "hr")
                record["HR_df"] = hr_df
                record["fs_hr"] = fs_hr

            # EDA
            if "EDA.csv" in files:
                eda_path = os.path.join(root, "EDA.csv")
                eda_df, fs_eda = load_empatica_timeseries(eda_path, "eda")
                record["EDA_df"] = eda_df
                record["fs_eda"] = fs_eda

            # Metadata
            parts = root.split(os.sep)
            record["student"] = parts[-2]
            record["exam"] = parts[-1]

            records.append(record)   # ← IMPORTANT


    # -----------------------------------------------------------
    # PREPROCESS + FEATURE EXTRACTION
    # -----------------------------------------------------------
    from concurrent.futures import as_completed, ProcessPoolExecutor

    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(process_record, r) for r in records]

        for future in as_completed(futures):
            print(future.result())

