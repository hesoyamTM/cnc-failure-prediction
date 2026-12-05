"""Exploratory validation of the vibration channel on real DiSco DAT files.

This module does not claim to validate the 24-hour failure classifier.  The DAT
records contain raw voltage waveforms but no temperatures, operating hours,
warnings or failures in the following 24 hours.  It validates the ingestion and
feature-extraction path for the one feature family shared with A08: vibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HEADER_BYTES = 15_245
BETWEEN_CHANNELS_BYTES = 9
TRAILER_BYTES = 5
SENSOR_SENSITIVITY_V_PER_M_S2 = 0.0039


def printable_name(path: Path) -> str:
    """Make names from legacy ZIP encodings safe for UTF-8 result files."""
    return path.name.encode("utf-8", errors="replace").decode("utf-8")


def describe_record(path: Path) -> dict:
    """Return the acquisition settings recoverable from the supplied files."""
    name = path.name
    if "AXILE" in name.upper():
        return {"condition": "axile_cutting", "channels": 1,
                "sample_rate_hz": 1 / 9e-6}
    if "(02)" in name:
        return {"condition": "idle", "channels": 2, "sample_rate_hz": 100_000.0}
    if "(09-2)" in name:
        return {"condition": "new_inserts", "channels": 2, "sample_rate_hz": 20_000.0}
    if "(09-6)" in name:
        return {"condition": "medium_wear", "channels": 2, "sample_rate_hz": 20_000.0}
    if "(10-1)" in name:
        return {"condition": "limit_wear", "channels": 2, "sample_rate_hz": 20_000.0}
    raise ValueError(f"Unknown supplied DAT layout: {name}")


def read_disco_dat(path: Path) -> tuple[list[np.ndarray], dict]:
    """Decode the DiSco files supplied with the hackathon vibration dataset."""
    settings = describe_record(path)
    raw = path.read_bytes()
    if settings["channels"] == 1:
        payload = len(raw) - HEADER_BYTES - TRAILER_BYTES
        if payload <= 0 or payload % 8:
            raise ValueError(f"Unexpected one-channel DAT size: {path}")
        n = payload // 8
        channels = [np.frombuffer(raw, dtype="<f8", count=n,
                                  offset=HEADER_BYTES).copy()]
    else:
        payload = len(raw) - HEADER_BYTES - BETWEEN_CHANNELS_BYTES - TRAILER_BYTES
        if payload <= 0 or payload % 16:
            raise ValueError(f"Unexpected two-channel DAT size: {path}")
        n = payload // 16
        first = np.frombuffer(raw, dtype="<f8", count=n,
                              offset=HEADER_BYTES).copy()
        second_offset = HEADER_BYTES + n * 8 + BETWEEN_CHANNELS_BYTES
        second = np.frombuffer(raw, dtype="<f8", count=n,
                               offset=second_offset).copy()
        channels = [first, second]

    if not all(np.isfinite(channel).all() for channel in channels):
        raise ValueError(f"DAT contains non-finite decoded values: {path}")
    settings["samples_per_channel"] = int(n)
    settings["duration_s"] = float(n / settings["sample_rate_hz"])
    settings["sha256"] = hashlib.sha256(raw).hexdigest()
    return channels, settings


def excess_kurtosis(x: np.ndarray) -> float:
    centered = x - x.mean()
    variance = np.mean(centered ** 2)
    return float(np.mean(centered ** 4) / variance ** 2 - 3) if variance else 0.0


def band_rms(x: np.ndarray, sample_rate_hz: float, low: float, high: float) -> float:
    centered = x - x.mean()
    spectrum = np.fft.rfft(centered)
    frequency = np.fft.rfftfreq(len(centered), 1 / sample_rate_hz)
    spectrum[(frequency < low) | (frequency >= high)] = 0
    filtered = np.fft.irfft(spectrum, n=len(centered))
    return float(np.sqrt(np.mean(filtered ** 2)))


def vibration_velocity_mm_s(x: np.ndarray, sample_rate_hz: float,
                            low: float = 10.0, high: float = 1000.0) -> np.ndarray:
    """Integrate calibrated acceleration in the frequency domain."""
    acceleration = (x - x.mean()) / SENSOR_SENSITIVITY_V_PER_M_S2
    spectrum = np.fft.rfft(acceleration)
    frequency = np.fft.rfftfreq(len(acceleration), 1 / sample_rate_hz)
    selected = (frequency >= low) & (frequency <= high)
    velocity_spectrum = np.zeros_like(spectrum, dtype=complex)
    velocity_spectrum[selected] = spectrum[selected] / (2j * np.pi * frequency[selected])
    velocity_m_s = np.fft.irfft(velocity_spectrum, n=len(acceleration))
    return velocity_m_s * 1000


def channel_features(x: np.ndarray, sample_rate_hz: float, velocity: np.ndarray) -> dict:
    centered = x - x.mean()
    rms_v = float(np.sqrt(np.mean(centered ** 2)))
    peak_v = float(np.max(np.abs(centered)))
    return {
        "mean_v": float(x.mean()),
        "rms_v": rms_v,
        "peak_abs_v": peak_v,
        "crest_factor": peak_v / rms_v if rms_v else 0.0,
        "excess_kurtosis": excess_kurtosis(x),
        "acceleration_rms_m_s2": rms_v / SENSOR_SENSITIVITY_V_PER_M_S2,
        "velocity_rms_10_1000_mm_s": float(np.sqrt(np.mean(velocity ** 2))),
        "rms_10_100_hz_v": band_rms(x, sample_rate_hz, 10, 100),
        "rms_100_500_hz_v": band_rms(x, sample_rate_hz, 100, 500),
        "rms_500_1000_hz_v": band_rms(x, sample_rate_hz, 500, 1000),
        "rms_1000_3000_hz_v": band_rms(x, sample_rate_hz, 1000, 3000),
        "rms_3000_7000_hz_v": band_rms(x, sample_rate_hz, 3000, 7000),
    }


def window_features(velocity: np.ndarray, sample_rate_hz: float,
                    window_seconds: float) -> list[dict]:
    step = max(1, round(sample_rate_hz * window_seconds))
    rows = []
    for start in range(0, len(velocity), step):
        window = velocity[start:start + step]
        rms = float(np.sqrt(np.mean(window ** 2)))
        peak = float(np.max(np.abs(window)))
        rows.append({
            "start_s": start / sample_rate_hz,
            "end_s": (start + len(window)) / sample_rate_hz,
            "samples": len(window),
            "velocity_std_mm_s": float(np.std(window)),
            "velocity_rms_mm_s": rms,
            "velocity_peak_abs_mm_s": peak,
            "velocity_peak_factor": peak / rms if rms else np.nan,
        })
    return rows


def save_window_plot(windows: pd.DataFrame, output: Path, title: str) -> plt.Figure:
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for channel, rows in windows.groupby("channel"):
        t = (rows["start_s"] + rows["end_s"]) / 2
        line, = axes[0].plot(t, rows["velocity_rms_mm_s"], ".-", label=f"СКЗ, канал {channel}")
        axes[0].plot(t, rows["velocity_std_mm_s"], "--", color=line.get_color(),
                     label=f"СКО, канал {channel}")
        axes[1].plot(t, rows["velocity_peak_abs_mm_s"], ".-", label=f"Канал {channel}")
        axes[2].plot(t, rows["velocity_peak_factor"], ".-", label=f"Канал {channel}")
    for axis, ylabel in zip(axes, ("СКЗ и СКО, мм/с", "Пик по модулю, мм/с", "Пик-фактор")):
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    axes[-1].set_xlabel("Середина окна от начала записи, с")
    fig.suptitle(f"Виброскорость · {title} · 10–1000 Гц")
    fig.savefig(output, dpi=160)
    return fig


def save_plot(records: list[dict], output: Path) -> None:
    wear = [r for r in records if r["settings"]["condition"] in
            {"new_inserts", "medium_wear", "limit_wear"}]
    order = {"new_inserts": 0, "medium_wear": 1, "limit_wear": 2}
    wear.sort(key=lambda r: order[r["settings"]["condition"]])
    if not wear:
        return
    fig, axes = plt.subplots(len(wear), 1, figsize=(11, 7), sharex=False, squeeze=False)
    for axis, record in zip(axes[:, 0], wear):
        fs = record["settings"]["sample_rate_hz"]
        x = record["channels"][1] if len(record["channels"]) > 1 else record["channels"][0]
        step = max(1, len(x) // 5000)
        t = np.arange(0, len(x), step) / fs
        axis.plot(t, x[::step], linewidth=0.55)
        axis.set_title(record["settings"]["condition"])
        axis.set_ylabel("V")
        axis.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("Time, s")
    fig.suptitle("Real DiSco vibration records: channel 2")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run(dat_root: Path, output_dir: Path, window_seconds: float = 1.0,
        show: bool = False) -> None:
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Укажите положительную длительность окна в секундах")
    candidates = [dat_root] if dat_root.is_file() else dat_root.rglob("*")
    paths = sorted(path for path in candidates if path.is_file() and path.suffix.lower() == ".dat")
    if not paths:
        raise FileNotFoundError(f"No DAT files under {dat_root}")
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory = []
    feature_rows = []
    window_tables = []
    records = []
    for record_number, path in enumerate(paths, start=1):
        channels, settings = read_disco_dat(path)
        records.append({"path": path, "channels": channels, "settings": settings})
        safe_name = printable_name(path)
        inventory.append({"file": safe_name, **settings})
        rows = []
        for index, channel in enumerate(channels, start=1):
            fs = settings["sample_rate_hz"]
            velocity = vibration_velocity_mm_s(channel, fs)
            feature_rows.append({"file": safe_name, "condition": settings["condition"],
                                 "channel": index, **channel_features(channel, fs, velocity)})
            rows.extend({"file": safe_name, "condition": settings["condition"], "channel": index,
                         **row} for row in window_features(velocity, fs, window_seconds))
        windows = pd.DataFrame(rows)
        window_tables.append(windows)
        graph = output_dir / f"velocity_{record_number:02d}_{settings['condition']}.png"
        figure = save_window_plot(windows, graph, settings["condition"])
        if not show:
            plt.close(figure)

    inventory_df = pd.DataFrame(inventory)
    features_df = pd.DataFrame(feature_rows)
    inventory_df.to_csv(output_dir / "dat_inventory.csv", index=False, encoding="utf-8-sig")
    features_df.to_csv(output_dir / "real_signal_features.csv", index=False,
                       encoding="utf-8-sig")
    pd.concat(window_tables, ignore_index=True).to_csv(
        output_dir / "vibration_windows.csv", index=False, encoding="utf-8-sig")
    save_plot(records, output_dir / "real_wear_signals.png")

    wear = features_df[features_df["condition"].isin(
        ["new_inserts", "medium_wear", "limit_wear"])]
    distinct = bool(wear.groupby(["condition", "channel"])["rms_v"].mean().nunique() > 1)
    band_order = ["new_inserts", "medium_wear", "limit_wear"]
    band_values = (wear[wear["channel"] == 2].groupby("condition")["rms_500_1000_hz_v"].mean()
                   .reindex(band_order))
    monotonic_band = bool(band_values.notna().all() and
                          np.all(np.diff(band_values.to_numpy()) > 0))
    summary = {
        "dat_files": int(len(inventory_df)),
        "total_recording_seconds": round(float(inventory_df["duration_s"].sum()), 3),
        "all_values_decoded_and_finite": True,
        "wear_conditions_have_different_signal_features": distinct,
        "channel_2_500_1000_hz_rms_v": {
            key: round(float(value), 8) if pd.notna(value) else None
            for key, value in band_values.items()
        },
        "channel_2_500_1000_hz_increases_with_supplied_wear_labels": monotonic_band,
        "validates": [
            "binary DAT ingestion",
            "voltage-to-acceleration conversion",
            "vibration feature extraction",
            "exploratory distinction between supplied operating conditions",
            "an exploratory monotonic trend in one precomputed frequency band",
        ],
        "does_not_validate": [
            "24-hour failure probability",
            "24-hour tabular-model performance on real failures",
            "generalization to another machine or production period",
        ],
        "reason": "DAT files contain seconds of waveforms and no 24-hour failure outcomes or other A08 predictors.",
    }
    (output_dir / "real_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Таблица и графики виброскорости сохранены в {output_dir}")
    if show:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dat_root", type=Path, help="Место хранения записей DAT или отдельный DAT-файл")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "real_validation")
    parser.add_argument("--window-seconds", type=float, default=1.0, help="Длительность окна, с")
    parser.add_argument("--show", action="store_true", help="Открыть графики после расчёта")
    args = parser.parse_args()
    run(args.dat_root, args.output_dir, args.window_seconds, args.show)


if __name__ == "__main__":
    main()
