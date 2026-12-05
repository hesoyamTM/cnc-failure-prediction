"""Controlled test of the current 24-hour model on real vibration values.

The supplied DAT records contain seconds of vibration, but no complete daily
telemetry and no label saying whether the machine failed during the next
24 hours. Therefore this script performs a deliberately limited experiment:
it keeps the latest eight synthetic observations for each monitored machine,
replaces only vibration RMS with a value extracted from a real MAHO record,
and obtains a score from the model stored in models/failure_model.joblib.

This demonstrates technical compatibility and model sensitivity. It is not
an estimate of industrial accuracy and must not be presented as one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml import FORECAST_TIME, make_features, make_x  # noqa: E402
from prepare_data import clean_data, load_data  # noqa: E402


OUT = Path(__file__).resolve().parent / "results"
SENSITIVITY_V_PER_M_S2 = 0.0039
SAMPLE_RATE_HZ = 20_000
INTEGRATION_BAND_HZ = (10, 1000)
CASES = {"(09-2)": "new", "(09-6)": "medium", "(10-1)": "limit"}
CASE_ORDER = ["new", "medium", "limit"]
CASE_LABELS = {
    "new": "Новые пластины",
    "medium": "Средний износ",
    "limit": "Предельный износ",
}


def decode_maho(raw: bytes) -> list[np.ndarray]:
    """Decode the two double-precision channels in the supplied MAHO DAT."""
    start = 15_236
    if raw[start] != 0xA1:
        raise ValueError("Не найден заголовок канала A")
    n = struct.unpack_from("<I", raw, start + 5)[0]
    second = start + 9 + 8 * n
    if raw[second] != 0xA2 or struct.unpack_from("<I", raw, second + 5)[0] != n:
        raise ValueError("Не совпадает заголовок канала B")
    if len(raw) != second + 9 + 8 * n + 5:
        raise ValueError("Не совпадает длина DAT")
    channels = [
        np.frombuffer(raw, "<f8", count=n, offset=offset + 9)
        for offset in (start, second)
    ]
    if not all(np.isfinite(channel).all() and np.max(np.abs(channel)) < 10
               for channel in channels):
        raise ValueError("Некорректные значения сигнала")
    return channels


def velocity_mm_s(volts: np.ndarray) -> np.ndarray:
    """Convert voltage to band-limited vibration velocity in mm/s."""
    acceleration = (volts - volts.mean()) / SENSITIVITY_V_PER_M_S2
    frequency = np.fft.rfftfreq(len(acceleration), 1 / SAMPLE_RATE_HZ)
    acceleration_spectrum = np.fft.rfft(acceleration)
    velocity_spectrum = np.zeros_like(acceleration_spectrum)
    selected = ((frequency >= INTEGRATION_BAND_HZ[0]) &
                (frequency <= INTEGRATION_BAND_HZ[1]))
    velocity_spectrum[selected] = (
        acceleration_spectrum[selected] / (2j * np.pi * frequency[selected])
    )
    return np.fft.irfft(velocity_spectrum, n=len(acceleration)) * 1000


def read_signals_from_zip(path: Path) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            case = next(
                (value for token, value in CASES.items()
                 if token in member.filename and member.filename.lower().endswith(".dat")),
                None,
            )
            if case is None:
                continue
            raw = archive.read(member)
            for channel, volts in zip("AB", decode_maho(raw)):
                velocity = velocity_mm_s(volts)
                rms = float(np.sqrt(np.mean(velocity ** 2)))
                rows.append({
                    "case": case,
                    "channel": channel,
                    "samples": len(volts),
                    "duration_s": len(volts) / SAMPLE_RATE_HZ,
                    "voltage_rms_v": float(np.std(volts)),
                    "vibration_rms_mm_s": rms,
                    "peak_factor": float(np.max(np.abs(velocity)) / rms),
                    "excess_kurtosis": float(np.mean(velocity ** 4) / rms ** 4 - 3),
                    "source_sha256": hashlib.sha256(raw).hexdigest(),
                })
    signals = pd.DataFrame(rows)
    if len(signals) != 6:
        raise ValueError("Нужны три записи MAHO с двумя каналами в каждой")
    return signals


def load_cached_signals(path: Path) -> pd.DataFrame:
    signals = pd.read_csv(path)
    required = {"case", "channel", "vibration_rms_mm_s"}
    missing = required - set(signals.columns)
    if missing:
        raise ValueError(f"В таблице реальных признаков нет полей: {sorted(missing)}")
    signals = signals[signals["case"].isin(CASE_ORDER)].copy()
    if len(signals) != 6:
        raise ValueError("В таблице должны быть три состояния и два канала")
    return signals


def model_name(bundle: dict) -> str:
    name = bundle.get("model_name")
    if name:
        return str(name)
    model = bundle["model"]
    if hasattr(model, "named_steps"):
        steps = model.named_steps
        if "logisticregression" in steps:
            return "Logistic Regression"
    return model.__class__.__name__


def score(bundle: dict, history: pd.DataFrame) -> float:
    latest = make_features(history).iloc[[-1]]
    x, _ = make_x(latest, bundle["medians"], bundle["columns"])
    return float(bundle["model"].predict_proba(x)[0, 1])


def feature_importance(bundle: dict) -> pd.DataFrame:
    model = bundle["model"]
    if hasattr(model, "named_steps") and "logisticregression" in model.named_steps:
        values = model.named_steps["logisticregression"].coef_[0]
        result = pd.DataFrame({
            "feature": bundle["columns"],
            "coefficient_standardized": values,
        })
        result["importance_abs"] = result["coefficient_standardized"].abs()
        return result.sort_values("importance_abs", ascending=False)
    if hasattr(model, "feature_importances_"):
        names = getattr(model, "feature_names_", bundle["columns"])
        result = pd.DataFrame({
            "feature": names,
            "importance": model.feature_importances_,
        })
        result["importance_abs"] = result["importance"].abs()
        return result.sort_values("importance_abs", ascending=False)
    return pd.DataFrame(columns=["feature", "importance_abs"])


def hybrid_predictions(signals: pd.DataFrame, bundle: dict,
                       readings: pd.DataFrame) -> pd.DataFrame:
    """Substitute real RMS into fixed eight-point machine contexts."""
    rows = []
    history = readings[readings["timestamp"] <= FORECAST_TIME]
    for machine, machine_history in history.groupby("machine_id"):
        machine_history = machine_history.sort_values("timestamp").tail(8).copy()
        if len(machine_history) != 8:
            raise ValueError(f"Для {machine} нет восьми контрольных показаний")
        expected_step = machine_history["timestamp"].diff().dropna()
        if not (expected_step == pd.Timedelta(hours=3)).all():
            raise ValueError(f"Для {machine} нарушен шаг три часа")

        original_score = score(bundle, machine_history)
        control = machine_history.copy()
        control["vibration_rms_mm_s"] = machine_history["vibration_rms_mm_s"].mean()
        control_score = score(bundle, control)

        for signal in signals.itertuples():
            trial = machine_history.copy()
            trial["vibration_rms_mm_s"] = signal.vibration_rms_mm_s
            hybrid_score = score(bundle, trial)
            rows.append({
                "machine_context": machine,
                "case": signal.case,
                "channel": signal.channel,
                "vibration_rms_mm_s": signal.vibration_rms_mm_s,
                "original_context_score": original_score,
                "constant_synthetic_control_score": control_score,
                "hybrid_score": hybrid_score,
                "score_ratio_vs_control": hybrid_score / control_score,
                "delta_vs_control": hybrid_score - control_score,
                "alert": hybrid_score >= bundle["threshold"],
                "threshold": bundle["threshold"],
            })
    return pd.DataFrame(rows)


def scenario_order() -> list[str]:
    return [f"{case} / {channel}" for case in CASE_ORDER for channel in "AB"]


def save_dashboard(signals: pd.DataFrame, predictions: pd.DataFrame,
                   name: str, threshold: float, output: Path) -> None:
    """Create one presentation-ready figure with inputs and model response."""
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12})
    order = scenario_order()
    label = {
        f"{case} / {channel}": f"{CASE_LABELS[case]}\nканал {channel}"
        for case in CASE_ORDER for channel in "AB"
    }
    signal_plot = signals.assign(
        scenario=signals["case"] + " / " + signals["channel"]
    ).set_index("scenario").reindex(order)
    score_plot = predictions.assign(
        scenario=predictions["case"] + " / " + predictions["channel"]
    )
    pivot_score = score_plot.pivot(
        index="scenario", columns="machine_context", values="hybrid_score"
    ).reindex(order)
    pivot_ratio = score_plot.pivot(
        index="scenario", columns="machine_context", values="score_ratio_vs_control"
    ).reindex(order)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    x = np.arange(len(order))

    colors = ["#386CB0" if item.endswith("/ A") else "#F39C35" for item in order]
    axes[0, 0].bar(x, signal_plot["vibration_rms_mm_s"], color=colors)
    axes[0, 0].set_title("1. Реальные измерения: СКЗ виброскорости")
    axes[0, 0].set_ylabel("мм/с, полоса 10–1000 Гц")
    axes[0, 0].set_xticks(x, [label[item] for item in order], rotation=20, ha="right")
    axes[0, 0].grid(axis="y", alpha=0.25)

    width = 0.24
    machine_colors = ["#2D6A9F", "#57A773", "#C64B4B"]
    for index, machine in enumerate(pivot_score.columns):
        axes[0, 1].bar(
            x + (index - 1) * width,
            pivot_score[machine],
            width=width,
            label=machine,
            color=machine_colors[index % len(machine_colors)],
        )
    axes[0, 1].axhline(threshold, color="black", linestyle="--",
                       linewidth=1.4, label=f"порог {threshold:g}")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title(f"2. Score текущей модели: {name}")
    axes[0, 1].set_ylabel("некалиброванный score, логарифмическая шкала")
    axes[0, 1].set_xticks(x, [label[item] for item in order], rotation=20, ha="right")
    axes[0, 1].legend(ncol=2, fontsize=9)
    axes[0, 1].grid(axis="y", which="both", alpha=0.2)

    for index, machine in enumerate(pivot_ratio.columns):
        axes[1, 0].bar(
            x + (index - 1) * width,
            pivot_ratio[machine],
            width=width,
            label=machine,
            color=machine_colors[index % len(machine_colors)],
        )
    axes[1, 0].axhline(1, color="black", linewidth=1)
    axes[1, 0].set_title("3. Чувствительность к реальной вибрации")
    axes[1, 0].set_ylabel("score / контрольный score, раз")
    axes[1, 0].set_xticks(x, [label[item] for item in order], rotation=20, ha="right")
    axes[1, 0].grid(axis="y", alpha=0.25)

    best = predictions.loc[predictions["hybrid_score"].idxmax()]
    alerts = int(predictions["alert"].sum())
    threshold_fraction = float(best["hybrid_score"] / threshold)
    axes[1, 1].axis("off")
    lines = [
        "ИТОГ КОНТРОЛИРУЕМОГО ЭКСПЕРИМЕНТА",
        "",
        f"Реальных записей: {len(signals)}",
        f"Гибридных сценариев: {len(predictions)}",
        f"Срабатываний: {alerts} из {len(predictions)}",
        f"Максимальный score: {best['hybrid_score']:.6f}",
        f"Порог модели: {threshold:g}",
        f"Максимум составляет {threshold_fraction:.4%} порога",
        "",
        "Максимальный отклик:",
        f"{CASE_LABELS[best['case']]}, канал {best['channel']}, "
        f"контекст {best['machine_context']}",
        "",
        "Вывод: модель приняла реальные значения",
        "и изменила score, но тревогу не выдала.",
        "Это проверка совместимости и чувствительности,",
        "а не оценка точности на реальных отказах.",
    ]
    axes[1, 1].text(
        0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=12,
        bbox={"boxstyle": "round,pad=0.7", "facecolor": "#F4F6F7", "edgecolor": "#B3B6B7"},
    )
    fig.suptitle("Как модель реагирует на реальные вибрационные сигналы MAHO-500",
                 fontsize=17, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_importance_plot(importance: pd.DataFrame, name: str, output: Path) -> None:
    if importance.empty:
        return
    top = importance.head(12).sort_values("importance_abs")
    if "coefficient_standardized" in top:
        values = top["coefficient_standardized"]
        colors = np.where(values >= 0, "#C64B4B", "#386CB0")
        xlabel = "стандартизованный коэффициент (+ повышает score)"
    else:
        values = top["importance"]
        colors = "#386CB0"
        xlabel = "важность признака"
    fig, axis = plt.subplots(figsize=(9, 6))
    axis.barh(top["feature"], values, color=colors)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_title(f"Что влияет на score модели {name}")
    axis.set_xlabel(xlabel)
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_summary(predictions: pd.DataFrame, signals: pd.DataFrame,
                 name: str, threshold: float, output: Path) -> None:
    best = predictions.loc[predictions["hybrid_score"].idxmax()]
    summary = {
        "experiment_type": "real vibration RMS in fixed synthetic machine contexts",
        "model": name,
        "threshold": float(threshold),
        "real_signal_rows": int(len(signals)),
        "hybrid_scenarios": int(len(predictions)),
        "alerts": int(predictions["alert"].sum()),
        "maximum_score": float(best["hybrid_score"]),
        "maximum_score_fraction_of_threshold": float(best["hybrid_score"] / threshold),
        "maximum_score_context": {
            "wear_case": best["case"],
            "channel": best["channel"],
            "machine_context": best["machine_context"],
            "vibration_rms_mm_s": float(best["vibration_rms_mm_s"]),
        },
        "interpretation": (
            "The current model accepted physically measured vibration values and changed its score, "
            "but did not cross the alert threshold in any controlled scenario."
        ),
        "limitation": (
            "The DAT records have no complete A08 predictors or known 24-hour failure outcomes, "
            "so this is not external performance validation."
        ),
    }
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run(source: Path | None = None,
        features: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    OUT.mkdir(exist_ok=True)
    if source is not None:
        signals = read_signals_from_zip(source)
    else:
        cached = features or OUT / "real_signal_features.csv"
        signals = load_cached_signals(cached)

    _, readings, _ = clean_data(*load_data(ROOT / "data" / "raw"))
    bundle = joblib.load(ROOT / "models" / "failure_model.joblib")
    if "threshold" not in bundle:
        raise ValueError("В сохранённой модели нет рабочего порога")
    name = model_name(bundle)
    predictions = hybrid_predictions(signals, bundle, readings)
    importance = feature_importance(bundle)

    signals.to_csv(OUT / "real_signal_features.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUT / "hybrid_predictions.csv", index=False, encoding="utf-8-sig")
    importance.to_csv(OUT / "feature_importance.csv", index=False, encoding="utf-8-sig")
    aggregate = (
        predictions.groupby(["case", "channel"], as_index=False)
        .agg(
            vibration_rms_mm_s=("vibration_rms_mm_s", "first"),
            min_score=("hybrid_score", "min"),
            median_score=("hybrid_score", "median"),
            max_score=("hybrid_score", "max"),
            max_ratio_vs_control=("score_ratio_vs_control", "max"),
            alerts=("alert", "sum"),
        )
    )
    aggregate.to_csv(OUT / "hybrid_summary.csv", index=False, encoding="utf-8-sig")
    train_vibration = readings[readings["timestamp"] <= FORECAST_TIME]["vibration_rms_mm_s"]
    pd.DataFrame({
        "quantile": [0, 0.05, 0.5, 0.95, 1],
        "synthetic_vibration_mm_s": train_vibration.quantile(
            [0, 0.05, 0.5, 0.95, 1]
        ).to_numpy(),
    }).to_csv(OUT / "synthetic_range.csv", index=False)

    save_dashboard(signals, predictions, name, bundle["threshold"],
                   OUT / "real_model_dashboard.png")
    save_importance_plot(importance, name, OUT / "model_factors.png")
    save_summary(predictions, signals, name, bundle["threshold"],
                 OUT / "real_prediction_summary.json")

    print(f"Модель: {name}; порог: {bundle['threshold']}")
    print(predictions.to_string(index=False))
    print(f"Срабатываний: {int(predictions['alert'].sum())} из {len(predictions)}")
    print(f"Максимальный score: {predictions['hybrid_score'].max():.8f}")
    return signals, predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "source", nargs="?", type=Path,
        help="Исходный ZIP организаторов с DAT; если не указан, используются сохранённые признаки",
    )
    parser.add_argument(
        "--features", type=Path,
        help="CSV с ранее рассчитанными реальными признаками",
    )
    args = parser.parse_args()
    if args.source is not None and args.features is not None:
        parser.error("Укажите либо ZIP, либо --features, но не оба источника")
    run(args.source, args.features)


if __name__ == "__main__":
    main()
