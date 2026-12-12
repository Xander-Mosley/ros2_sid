#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import TextArea, HPacker, AnchoredOffsetbox
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from brokenaxes import brokenaxes

from ros2_sid.signal_processing_utils import (
    linear_diff, poly_diff,
    EMALowPass, EMALowPass_vdt,
    ButterworthLowPass, ButterworthLowPass_vdt,
    ButterworthLowPass_2O, ButterworthLowPass_2Ovdt,
    ButterworthLowPass_4O, ButterworthLowPass_4OCascaded, ButterworthLowPass_4Ovdt, ButterworthLowPass_4OvdtCascaded,
    ButterworthHighPass_2O, ButterworthHighPass_2Ovdt,
    ButterworthHighPass_4O, ButterworthHighPass_4OCascaded, ButterworthHighPass_4Ovdt, ButterworthHighPass_4OvdtCascaded
)
from ros2_sid.realtime_ols_utils import (
    CircularBuffer, RecursiveFourierTransform, RegressorData, ordinary_least_squares,
    modeled_outputs, residuals, mean_squared_errors, coefficient_of_determination, confidence_intervals,
    variance_inflation_factors, singular_value_decomposition, matrix_correlation,
)


# __all__ = []
__author__ = "Xander D Mosley"
__email__ = "XanderDMosley.Engineer@gmail.com"


POST_PROCESS_DIR = Path(__file__).resolve().parent
TOPIC_DATA_FILES = POST_PROCESS_DIR / "topic_data_files"

MINIMUM_FREQUENCY_HZ = 0.1
ALIAS_FREQUENCY_HZ = 7.5
DIFFER_WINDOW = 5

TRAINING_WINDOWS = [
    (308, 323),
]
TESTING_WINDOWS = [
    (380, 395),
    (441, 456),
]

MODEL_PLOTS = POST_PROCESS_DIR / "model_plots" / "batch"
MODEL_SUBFOLDER = "2026-11-20_Tiguar/LowerFrequency/AmpTest/50perc"


@dataclass
class Gyroscope:
    timestamps: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    gz: np.ndarray

@dataclass
class RCOutput:
    timestamps: np.ndarray
    ch1: np.ndarray
    ch2: np.ndarray
    ch3: np.ndarray
    ch4: np.ndarray
    ch5: np.ndarray
    ch6: np.ndarray
    ch7: np.ndarray
    ch8: np.ndarray

@dataclass
class FlightData:
    gyro: Gyroscope
    rcou: RCOutput

@dataclass
class OLSResult:
    timestamps: np.ndarray = field(default_factory=lambda: np.array([]))
    measured_output: np.ndarray = field(default_factory=lambda: np.array([]))
    regressors: np.ndarray = field(default_factory=lambda: np.array([]))
    parameters: np.ndarray = field(default_factory=lambda: np.array([]))

    modeled_output: np.ndarray = field(default_factory=lambda: np.array([]))
    residual: np.ndarray = field(default_factory=lambda: np.array([]))
    mean_squared_error: float = 0.0
    r_squared: float = 0.0

    modeled_output_ci: np.ndarray = field(default_factory=lambda: np.array([]))
    modeled_output_cip: np.ndarray = field(default_factory=lambda: np.array([]))
    parameter_cis: np.ndarray = field(default_factory=lambda: np.array([]))
    parameter_cips: np.ndarray = field(default_factory=lambda: np.array([]))

    regressor_vif_cods: np.ndarray = field(default_factory=lambda: np.array([]))
    regressor_condition_numbers: np.ndarray = field(default_factory=lambda: np.array([]))
    correlation_matrix: np.ndarray = field(default_factory=lambda: np.array([]))


def load_gyro_data(csv_path: str) -> Gyroscope:
    df = pd.read_csv(csv_path)
    return Gyroscope(
        timestamps=df['timestamp'].to_numpy(),
        gx=df['gx'].to_numpy(),
        gy=df['gy'].to_numpy(),
        gz=df['gz'].to_numpy(),
    )

def load_rcou_data(csv_path: str) -> RCOutput:
    df = pd.read_csv(csv_path)
    return RCOutput(
        timestamps=df['timestamp'].to_numpy(),
        ch1=df['rcout_ch1'].to_numpy(),
        ch2=df['rcout_ch2'].to_numpy(),
        ch3=df['rcout_ch3'].to_numpy(),
        ch4=df['rcout_ch4'].to_numpy(),
        ch5=df['rcout_ch5'].to_numpy(),
        ch6=df['rcout_ch6'].to_numpy(),
        ch7=df['rcout_ch7'].to_numpy(),
        ch8=df['rcout_ch8'].to_numpy(),
    )

def load_indi_data(data_dir: str) -> FlightData:
    gyro = load_gyro_data(f"{data_dir}/imu_data.csv")
    rcou = load_rcou_data(f"{data_dir}/rcout_data.csv")
    return FlightData(
        gyro=gyro,
        rcou=rcou,
    )

def load_sync_data(data_dir: str) -> FlightData:
    gyro = load_gyro_data(f"{data_dir}/synced_all_data.csv")
    rcou = load_rcou_data(f"{data_dir}/synced_all_data.csv")
    return FlightData(
        gyro=gyro,
        rcou=rcou,
    )


def unmix_vtail_commands(
        right_pos,
        right_neg,
        left_pos,
        left_neg,
        *,
        mixing_gain: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:

    right = (right_pos - right_neg) / 2.0
    left = (left_pos - left_neg) / 2.0
    elv = (left + right) / (2.0 * mixing_gain)
    rud = (left - right) / (2.0 * mixing_gain)

    return elv, rud

def filter_signal(
    timestamps: np.ndarray,
    signal: np.ndarray,
    filter_class: type,
    cutoff_frequency_hz: float,
    dt_in_init: bool = False,
    **filter_kwargs,
    ) -> np.ndarray:

    timestamps = np.asarray(timestamps, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if timestamps.size != signal.size:
        raise ValueError("Timestamps and signal must have equal lengths.")
    if timestamps.size < 2:
        raise ValueError("At least two samples are required.")
    if not np.all(np.isfinite(timestamps)) or not np.all(np.isfinite(signal)):
        raise ValueError("Timestamps and signal must contain finite values.")

    dt = np.diff(timestamps)
    if np.any(dt <= 0):
        raise ValueError("Timestamps must be strictly increasing.")
    dt_mean = np.mean(dt)

    filtered = np.zeros_like(signal)

    if dt_in_init:
        filt = filter_class(cutoff_frequency_hz, dt_mean, **filter_kwargs)

        for i in range(len(signal)):
            filtered[i] = filt.update(signal[i])

    else:
        filt = filter_class(cutoff_frequency_hz, **filter_kwargs)

        for i in range(len(signal)):
            dt_i = dt[i - 1] if i - 1 > 0 else dt[0]
            filtered[i] = filt.update(signal[i], dt_i)

    return filtered

def differentiate_signal(
    timestamps: np.ndarray,
    signal: np.ndarray,
    window_size: int = 5,
    polyorder: int = 3,
    eval_point: str = "center",
    ) -> np.ndarray:

    timestamps = np.asarray(timestamps, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if timestamps.size != signal.size:
        raise ValueError("Timestamps and signal must have equal lengths.")
    if window_size <= polyorder:
        raise ValueError("Window size must exceed polynomial order.")
    if window_size > len(signal):
        raise ValueError("Window size exceeds signal length.")
    if not np.all(np.isfinite(timestamps)) or not np.all(np.isfinite(signal)):
        raise ValueError("Timestamps and signal must contain finite values.")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")
    if eval_point not in ("start", "center", "end"):
        raise ValueError("Invalid evaluation point.")

    derivative = np.zeros_like(signal)
    
    for i in range(window_size, len(signal)):
        timestamps_window = timestamps[i - window_size:i]
        signal_window = signal[i - window_size:i]

        derivative[i] = poly_diff(
            timestamps_window,
            signal_window,
            polyorder=polyorder,
            eval_point=eval_point,
        )

    return derivative

def filter_flight_data(
    flight_data: FlightData,
    filter_type: type,
    cutoff_frequency_hz: float,
    dt_in_init: bool = False,
    *,
    groups: Sequence[str] = ("gyro", "rcou"),
    signals: Mapping[str, Sequence[str]] | None = None,
    **filter_kwargs,
    ) -> FlightData:

    valid_groups = ("gyro", "rcou")
    invalid_groups = set(groups) - set(valid_groups)
    if invalid_groups:
        raise ValueError(f"Invalid groups: {invalid_groups}")

    filtered_groups = {}
    for group_name in valid_groups:
        group = getattr(flight_data, group_name)

        selected_signals = (
            None if signals is None
            else signals.get(group_name, ())
        )

        filtered = {}
        for field in fields(group):
            name = field.name
            signal = getattr(group, name)

            if name == "timestamps":
                filtered[name] = signal
            elif (
                group_name in groups and
                (selected_signals is None or name in selected_signals)
                ):
                if np.all(signal == 0):
                    filtered[name] = signal.copy()
                else:
                    filtered[name] = filter_signal(
                        group.timestamps,
                        signal,
                        filter_type,
                        cutoff_frequency_hz,
                        dt_in_init,
                        **filter_kwargs,
                    )
            else:
                filtered[name] = signal

        filtered_groups[group_name] = type(group)(**filtered)

    return FlightData(**filtered_groups)

def differentiate_flight_data(
    flight_data: FlightData,
    window_size: int = 5,
    polyorder: int = 3,
    eval_point: str = "center",
    *,
    groups: Sequence[str] = ("gyro", "rcou"),
    signals: Mapping[str, Sequence[str]] | None = None,
    ) -> FlightData:

    valid_groups = ("gyro", "rcou")
    invalid_groups = set(groups) - set(valid_groups)
    if invalid_groups:
        raise ValueError(f"Invalid groups: {invalid_groups}")

    differentiated_groups = {}
    for group_name in valid_groups:
        group = getattr(flight_data, group_name)

        selected_signals = (
            None if signals is None
            else signals.get(group_name, ())
        )

        differentiated = {}
        for field in fields(group):
            name = field.name
            signal = getattr(group, name)

            if name == "timestamps":
                differentiated[name] = signal
            elif (
                group_name in groups and
                (selected_signals is None or name in selected_signals)
                ):
                differentiated[name] = differentiate_signal(
                    group.timestamps,
                    signal,
                    window_size,
                    polyorder,
                    eval_point,
                )
            else:
                differentiated[name] = signal

        differentiated_groups[group_name] = type(group)(**differentiated)

    return FlightData(**differentiated_groups)


def select_flight_window(
    flight_data: FlightData,
    windows: list[tuple[float, float]],
    ) -> FlightData:

    start_times = [start for start, _ in windows]
    end_times = [stop for _, stop in windows]

    if len(start_times) != len(end_times):
        raise ValueError("start_times and end_times must have equal lengths.")
    if len(start_times) == 0:
        raise ValueError("At least one time window must be provided.")

    start_times = np.atleast_1d(np.asarray(start_times, dtype=float))
    end_times = np.atleast_1d(np.asarray(end_times, dtype=float))

    if np.any(start_times > end_times):
        raise ValueError("Each start_time must precede its end_time.")
    if np.any(start_times[1:] <= end_times[:-1]):
        raise ValueError("Time windows must be chronological and non-overlapping.")

    def create_time_mask(t: np.ndarray) -> np.ndarray:
        mask = np.zeros(len(t), dtype=bool)
        for start, stop in zip(start_times, end_times):
            mask |= (t >= start) & (t <= stop)
        return mask

    gyro_mask = create_time_mask(flight_data.gyro.timestamps)
    gyro = Gyroscope(
        timestamps=flight_data.gyro.timestamps[gyro_mask],
        gx=flight_data.gyro.gx[gyro_mask],
        gy=flight_data.gyro.gy[gyro_mask],
        gz=flight_data.gyro.gz[gyro_mask],
    )

    rcou_mask = create_time_mask(flight_data.rcou.timestamps)
    rcou = RCOutput(
        timestamps=flight_data.rcou.timestamps[rcou_mask],
        ch1=flight_data.rcou.ch1[rcou_mask],
        ch2=flight_data.rcou.ch2[rcou_mask],
        ch3=flight_data.rcou.ch3[rcou_mask],
        ch4=flight_data.rcou.ch4[rcou_mask],
        ch5=flight_data.rcou.ch5[rcou_mask],
        ch6=flight_data.rcou.ch6[rcou_mask],
        ch7=flight_data.rcou.ch7[rcou_mask],
        ch8=flight_data.rcou.ch8[rcou_mask],
    )

    return FlightData(
        gyro=gyro,
        rcou=rcou,
    )

def concatenate_flight_data(
    *flight_data_instances: FlightData,
    ) -> FlightData:

    if len(flight_data_instances) < 2:
        raise ValueError("At least two FlightData instances are required.")

    for previous, current in zip(flight_data_instances[:-1], flight_data_instances[1:]):
        if current.gyro.t[0] <= previous.gyro.t[-1]:
            raise ValueError("Gyroscope time histories overlap or are not chronological.")
        if current.rcou.t[0] <= previous.rcou.t[-1]:
            raise ValueError("RC output time histories overlap or are not chronological.")

    gyro = Gyroscope(
        timestamps=np.concatenate([fd.gyro.timestamps for fd in flight_data_instances]),
        gx=np.concatenate([fd.gyro.gx for fd in flight_data_instances]),
        gy=np.concatenate([fd.gyro.gy for fd in flight_data_instances]),
        gz=np.concatenate([fd.gyro.gz for fd in flight_data_instances]),
    )

    rcou = RCOutput(
        timestamps=np.concatenate([fd.rcou.timestamps for fd in flight_data_instances]),
        ch1=np.concatenate([fd.rcou.ch1 for fd in flight_data_instances]),
        ch2=np.concatenate([fd.rcou.ch2 for fd in flight_data_instances]),
        ch3=np.concatenate([fd.rcou.ch3 for fd in flight_data_instances]),
        ch4=np.concatenate([fd.rcou.ch4 for fd in flight_data_instances]),
        ch5=np.concatenate([fd.rcou.ch5 for fd in flight_data_instances]),
        ch6=np.concatenate([fd.rcou.ch6 for fd in flight_data_instances]),
        ch7=np.concatenate([fd.rcou.ch7 for fd in flight_data_instances]),
        ch8=np.concatenate([fd.rcou.ch8 for fd in flight_data_instances]),
    )

    return FlightData(
        gyro=gyro,
        rcou=rcou,
    )

def train_ols_model(
    timestamps: np.ndarray,
    measured_output: np.ndarray,
    regressors: np.ndarray,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    ) -> OLSResult:

    if len(timestamps) != len(measured_output):
        raise ValueError("timestamps and measured_output must have equal lengths")
    if len(regressors) != len(timestamps):
        raise ValueError("All regressors must have the same length as timestamps")
    if start_time is not None and end_time is not None:
        if start_time > end_time:
            raise ValueError("start_time must be less than or equal to end_time")
        
    mask  = np.ones(len(timestamps), dtype=bool)

    if start_time is not None:
        mask &= timestamps >= start_time
    if end_time is not None:
        mask &= timestamps <= end_time

    timestamps = timestamps[mask]
    measured_output = measured_output[mask]
    regressors = regressors[mask, :]

    parameters = ordinary_least_squares(measured_output, regressors)
    modeled_output = modeled_outputs(regressors, parameters)
    residual = residuals(measured_output, regressors, parameters)
    mean_squared_error = mean_squared_errors(measured_output, regressors, parameters)
    r_squared = coefficient_of_determination(measured_output, regressors, parameters, adjusted=True)
    modeled_output_ci, parameter_cis = confidence_intervals(measured_output, regressors, parameters)
    regressor_vif_cods = variance_inflation_factors(regressors, return_cod=True)
    regressor_condition_numbers = singular_value_decomposition(regressors, return_cond_nums=True)
    correlation_matrix = matrix_correlation(regressors)

    return OLSResult(
        timestamps=timestamps,
        measured_output=measured_output,
        regressors=regressors,
        parameters=np.real(parameters).tolist(),
        modeled_output=modeled_output,
        residual=residual,
        mean_squared_error=mean_squared_error,
        r_squared=r_squared,
        modeled_output_ci=modeled_output_ci,
        modeled_output_cip=modeled_output_ci/modeled_output,
        parameter_cis=parameter_cis,
        parameter_cips=parameter_cis/parameters,
        regressor_vif_cods=regressor_vif_cods,
        regressor_condition_numbers=regressor_condition_numbers,
        correlation_matrix=correlation_matrix,
    )

def evaluate_ols_model(
    timestamps: np.ndarray,
    measured_output: np.ndarray,
    regressors: np.ndarray,
    parameters: np.ndarray,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    ) -> OLSResult:

    if len(timestamps) != len(measured_output):
        raise ValueError("timestamps and measured_output must have equal lengths")
    if len(regressors) != len(timestamps):
        raise ValueError("All regressors must have the same length as timestamps")
    if start_time is not None and end_time is not None:
        if start_time > end_time:
            raise ValueError("start_time must be less than or equal to end_time")
        
    mask  = np.ones(len(timestamps), dtype=bool)

    if start_time is not None:
        mask &= timestamps >= start_time
    if end_time is not None:
        mask &= timestamps <= end_time

    timestamps = timestamps[mask]
    measured_output = measured_output[mask]
    regressors = regressors[mask, :]

    modeled_output = modeled_outputs(regressors, parameters)
    residual = residuals(measured_output, regressors, parameters)
    mean_squared_error = mean_squared_errors(measured_output, regressors, parameters)
    r_squared = coefficient_of_determination(measured_output, regressors, parameters, adjusted=True)
    modeled_output_ci, parameter_cis = confidence_intervals(measured_output, regressors, parameters)
    regressor_vif_cods = variance_inflation_factors(regressors, return_cod=True)
    regressor_condition_numbers = singular_value_decomposition(regressors, return_cond_nums=True)
    correlation_matrix = matrix_correlation(regressors)

    return OLSResult(
        timestamps=timestamps,
        measured_output=measured_output,
        regressors=regressors,
        parameters=parameters,
        modeled_output=modeled_output,
        residual=residual,
        mean_squared_error=mean_squared_error,
        r_squared=r_squared,
        modeled_output_ci=modeled_output_ci,
        modeled_output_cip=modeled_output_ci/modeled_output,
        parameter_cis=parameter_cis,
        parameter_cips=parameter_cis/parameters,
        regressor_vif_cods=regressor_vif_cods,
        regressor_condition_numbers=regressor_condition_numbers,
        correlation_matrix=correlation_matrix,
    )


def plot_gyro(gyro_data: Gyroscope):
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(12, 8), sharex=True)

    signal_labels = [
        (gyro_data.gx, r"$g_x$"),
        (gyro_data.gy, r"$g_y$"),
        (gyro_data.gz, r"$g_z$")
    ]

    for ax, (signal, label) in zip(axes, signal_labels):
        ax.plot(gyro_data.timestamps, signal, linewidth=1.0)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Gyroscope Measurements")
    fig.tight_layout()

    return fig, axes

def plot_rcou(rcou_data: RCOutput):
    fig, axes = plt.subplots(nrows=8, ncols=1, figsize=(12, 12), sharex=True)

    signal_labels = [
        (rcou_data.ch1, "RC Output 1"),
        (rcou_data.ch2, "RC Output 2"),
        (rcou_data.ch3, "RC Output 3"),
        (rcou_data.ch4, "RC Output 4"),
        (rcou_data.ch5, "RC Output 5"),
        (rcou_data.ch6, "RC Output 6"),
        (rcou_data.ch7, "RC Output 7"),
        (rcou_data.ch8, "RC Output 8")
    ]

    for ax, (signal, label) in zip(axes, signal_labels):
        ax.plot(rcou_data.timestamps, signal, linewidth=1.0)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("RC Output Channels")
    fig.tight_layout()

    return fig, axes

def plot_commands(timestamps, ail, elv, rud, thrust):
    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(12, 10), sharex=True)

    signal_labels = [
        (ail, "Aileron"),
        (elv, "Elevator"),
        (rud, "Rudder"),
        (thrust, "Thrust")
    ]

    for ax, (signal, label) in zip(axes, signal_labels):
        ax.plot(timestamps, signal, linewidth=1.0)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Command Signals")
    fig.tight_layout()

    return fig, axes

def plot_output_regressor_correlation(
    timestamps: np.ndarray,
    measured_output: np.ndarray,
    regressors: np.ndarray,
    *,
    allow_nonuniform_sampling: bool = False,
    max_lag_seconds: float | None = None,
    original_regressors: np.ndarray | None = None,
    title_suffix: str | None = None,
    subtitle: str | None = None,
    regressor_names: list[str] | None = None,
    ) -> tuple[plt.Figure, np.ndarray]:

    if regressors.ndim == 1:
        regressors = regressors[:, np.newaxis]
    if original_regressors is not None:
        if original_regressors.ndim == 1:
            original_regressors = original_regressors[:, np.newaxis]
        if original_regressors.shape != regressors.shape:
            raise ValueError("original_regressors must have the same shape as regressors.")
    if len(timestamps) != len(measured_output):
        raise ValueError("timestamps and measured_output must have equal lengths.")
    if regressors.ndim != 2 or regressors.shape[0] != len(measured_output):
        raise ValueError("regressors must have shape (N, P).")
    if len(timestamps) < 3:
        raise ValueError("At least three samples are required.")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("timestamps must contain finite values.")

    dt_values = np.diff(timestamps)
    dt = np.median(dt_values)

    if not allow_nonuniform_sampling:
        if dt <= 0 or not np.allclose(dt_values, dt, rtol=1e-3, atol=1e-9):
            raise ValueError("timestamps must be strictly increasing and approximately uniform.")
    if max_lag_seconds is not None and max_lag_seconds < 0:
        raise ValueError("max_lag_seconds must be nonnegative.")

    num_samples, num_regressors = regressors.shape
    max_lag_samples = num_samples - 2

    if max_lag_seconds is not None:
        max_lag_samples = min(max_lag_samples, int(max_lag_seconds / dt))
    lags = np.arange(-max_lag_samples, max_lag_samples + 1)
    lag_times = lags * dt

    fig, axes = plt.subplots(
        num_regressors,
        1,
        figsize=(10, 3 * num_regressors),
        sharex=True,
        squeeze=False,
    )
    axes = axes.ravel()

    if regressor_names is None:
        regressor_names = [f"Regressor {i + 1}" for i in range(num_regressors)]
    elif len(regressor_names) != num_regressors:
        raise ValueError(
            f"Expected {num_regressors} regressor names, "
            f"got {len(regressor_names)}."
        )

    def calculate_correlation(regressor):
        correlations = np.full(len(lags), np.nan)
        for j, lag in enumerate(lags):
            if lag >= 0:
                output_segment = measured_output[lag:]
                regressor_segment = regressor[:num_samples - lag]
            else:
                output_segment = measured_output[:num_samples + lag]
                regressor_segment = regressor[-lag:]

            valid = np.isfinite(output_segment) & np.isfinite(regressor_segment)
            output_segment = output_segment[valid]
            regressor_segment = regressor_segment[valid]

            if len(output_segment) < 3:
                continue
            if np.std(output_segment) == 0 or np.std(regressor_segment) == 0:
                continue

            correlations[j] = np.corrcoef(output_segment, regressor_segment)[0, 1]

        return correlations
    
    for i, ax in enumerate(axes):
        # Original regressor correlation (background)
        if original_regressors is not None:
            original_correlation = calculate_correlation(original_regressors[:, i])
            ax.plot(
                lag_times,
                original_correlation,
                color="tab:orange",
                alpha=0.3,
                linewidth=1.5,
                marker='.',
                label="Original",
            )

        # Processed regressor correlation (foreground)
        correlation = calculate_correlation(regressors[:, i])
        ax.plot(
            lag_times,
            correlation,
            color="tab:blue",
            linewidth=1.5,
            marker='.',
            label="Shifted",
        )

        ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        ax.axvline(0, color="red", linewidth=0.8, linestyle="--", alpha=0.7)
        ax.set_title(f"{regressor_names[i]}")
        ax.set_ylabel("Correlation")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, alpha=0.3)

        if original_regressors is not None:
            ax.legend(loc="best")

    axes[-1].set_xlabel("Lag [s]")

    fig.suptitle(
        "Cross-Correlation: Measured Output vs. Regressors",
        fontweight="bold",
    )
    base_title = "Batch Least Squares - Measured Output Correlation"
    title_suf = f" {title_suffix}" if title_suffix else ""
    fig.suptitle(f"{base_title}{title_suf}", fontsize=14, fontweight='bold', y=0.98)
    if subtitle:
        fig.text(
            0.5,
            0.945,
            subtitle,
            ha='center',
            va='top',
            fontsize=10,
        )

    fig.tight_layout()

    return fig, axes

def plot_regressors(
    ols_result: OLSResult,
    *,
    windows: list[tuple[float, float]] | None = None,
    title_suffix: str | None = None,
    subtitle: str | None = None,
    output_name: str | None = None,
    output_yaxis: str | None = None,
    regressor_names: list[str] | None = None,
    regressor_yaxis: list[str] | None = None,
    ):

    timestamps = ols_result.timestamps
    measured_output = ols_result.measured_output
    regressors = ols_result.regressors

    num_regressors = regressors.shape[1]
    num_subplots = num_regressors + 1
    figsize = (12, 2.5 * num_subplots)

    if windows is None:
        windows = [
            (np.min(timestamps), np.max(timestamps))
        ]

    fig = plt.figure(figsize=figsize)

    fig.subplots_adjust(
        left=0.08,
        right=0.96,
        bottom=0.06,
        top=0.88,
        wspace=0.15,
        hspace=0.20,
    )

    gs = fig.add_gridspec(num_subplots, 1)
    axes = []
    for i in range(num_subplots):
        bax = brokenaxes(
            xlims=windows,
            hspace=0.05,
            fig=fig,
            subplot_spec=gs[i, 0],
        )
        axes.append(bax)

    output_name = "Measured Output" if output_name is None else output_name
    output_yaxis = "Output" if output_yaxis is None else output_yaxis

    axes[0].plot(timestamps, measured_output, marker='.')
    axes[0].set_title(output_name)
    axes[0].set_ylabel(output_yaxis)

    for ax in axes[0].axs:
        ax.grid(True)

    if regressor_names is None:
        regressor_names = [
            f"Regressor {i + 1}" for i in range(num_regressors)
        ]
    elif len(regressor_names) != num_regressors:
        raise ValueError(
            f"Expected {num_regressors} regressor names, "
            f"got {len(regressor_names)}."
        )
    if regressor_yaxis is None:
        regressor_yaxis = ["Value"] * num_regressors
    elif len(regressor_yaxis) != num_regressors:
        raise ValueError(
            f"Expected {num_regressors} regressor units, "
            f"got {len(regressor_yaxis)}."
        )

    for i in range(num_regressors):
        bax = axes[i + 1]
        bax.plot(timestamps, regressors[:, i], marker='.')
        bax.set_title(regressor_names[i])
        bax.set_ylabel(regressor_yaxis[i])
        for ax in bax.axs:
            ax.grid(True)

    fig.supxlabel("Time [s]")
    for bax in axes[:-1]:
        for ax in bax.axs:
            ax.tick_params(
                axis='x',
                bottom=False,
                labelbottom=False,
            )

    for bax in axes:
        for ax in bax.axs[1:]:
            ax.tick_params(
                axis='y',
                left=False,
                labelleft=False,
            )

    base_title = "Batch Least Squares - Regressors"
    title_suf = f" {title_suffix}" if title_suffix else ""
    fig.suptitle(
        f"{base_title}{title_suf}",
        fontsize=14,
        fontweight='bold',
        y=0.98
    )
    if subtitle:
        fig.text(
            0.5,
            0.945,
            subtitle,
            ha='center',
            va='top',
            fontsize=10,
        )

    return fig, axes

def plot_rotational_models(
    rol_result: OLSResult,
    pit_result: OLSResult,
    yaw_result: OLSResult,
    rc_command: RCOutput,
    *,
    windows: list[tuple[float, float]] | None = None,
    title_suffix: str | None = None,
    subtitle: str | None = None,
    ):

    ols_result_labels = [
        (rol_result, r"$\dot{p}$", "Roll", "tab:blue"),
        (pit_result, r"$\dot{q}$", "Pitch", "tab:orange"),
        (yaw_result, r"$\dot{r}$", "Yaw", "tab:green"),
    ]

    rotation_times = [
        np.asarray(result.timestamps, dtype=float).ravel()
        for result, *_ in ols_result_labels
    ]
    valid_times = [t for t in rotation_times if len(t) > 0]
    if not valid_times:
        raise ValueError("No rotational OLS results contain data.")
    start_time = min(t.min() for t in valid_times)
    end_time = max(t.max() for t in valid_times)

    if windows is None:
        windows = [(start_time, end_time)]
    windows = sorted(windows)
    for start, end in windows:
        if start >= end:
            raise ValueError("Each window must have start < end.")
    for (_, previous_end), (next_start, _) in zip(windows, windows[1:]):
        if next_start < previous_end:
            raise ValueError("Windows must not overlap.")
        
    fig = plt.figure(figsize=(12, 10))
    fig.subplots_adjust(
        left=0.12,
        right=0.84,
        bottom=0.06,
        top=0.88,
        hspace=0.20,
    )
    gs = fig.add_gridspec(
        nrows=4,
        ncols=1,
        height_ratios=[1, 1, 1, 0.55],
        hspace=0.25,
    )

    axes = []
    for i in range(4):
        ax = brokenaxes(
            xlims=windows,
            subplot_spec=gs[i],
            fig=fig,
            wspace=0.05,
        )
        axes.append(ax)

    for ax in axes:
        for sub_ax in ax.axs:
            sub_ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            sub_ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    for bax, (ols_result, ylabel, title, color) in zip(axes[:3], ols_result_labels):
        timestamps = np.asarray(ols_result.timestamps, dtype=float).ravel()
        measured = np.asarray(ols_result.measured_output, dtype=float).ravel()
        modeled = np.asarray(ols_result.modeled_output, dtype=float).ravel()
        modeled_ci = np.asarray(ols_result.modeled_output_ci, dtype=float).ravel()

        if not (len(timestamps) == len(measured) == len(modeled) == len(modeled_ci)):
            raise ValueError(
                f"{title}: timestamps, measured_output, "
                "modeled_output, and modeled_output_ci "
                "must have matching lengths."
            )
        if len(timestamps) == 0:
            raise ValueError(f"{title}: OLSResult contains no data.")

        bax.plot(timestamps, measured, color='black', linewidth=1.2)
        bax.plot(timestamps, modeled, color=color, linewidth=1.2)
        bax.fill_between(
            timestamps,
            modeled - modeled_ci,
            modeled + modeled_ci,
            color=color,
            alpha=0.3,
        )

        bax.big_ax.legend(
            handles=[
                Line2D([0], [0], color="black", linewidth=1.2),
                Patch(facecolor=color, alpha=0.3),
            ],
            labels=["Measured", "Modeled ±2σ"],
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0,
            fontsize=9,
        )

        bax.set_ylabel(f"{title},\n{ylabel} [rad/s$^2$]", fontsize=12)
        bax.grid(True, alpha=0.3)
        
        r_squared_color = (
            "#C62828" if ols_result.r_squared > 1.0 else
            "#218838" if ols_result.r_squared >= 0.75 else
            "#D97706" if ols_result.r_squared >= 0.50 else
            "#C62828"
        )
        mean_squared_error_text = TextArea(
            f"MSE = {ols_result.mean_squared_error:.2e}    "
            r"R$^2_{adj}$ = ",
            textprops=dict(fontsize=8),
        )
        r_squared_text = TextArea(
            f"{ols_result.r_squared:.2f}",
            textprops=dict(fontsize=8, color=r_squared_color),
        )
        packed_text = HPacker(
            children=[mean_squared_error_text, r_squared_text],
            align="center",
            pad=0,
            sep=0,
        )
        ax = bax.axs[-1]
        anchored_box = AnchoredOffsetbox(
            loc="lower right",
            child=packed_text,
            bbox_to_anchor=(0.995, 1.0),
            bbox_transform=bax.big_ax.transAxes,
            frameon=False,
            borderpad=0,
        )
        ax.add_artist(anchored_box)

    rc_time = np.asarray(rc_command.timestamps, dtype=float).ravel()
    if len(rc_time) == 0:
        raise ValueError("No RC command samples overlap the rotation results.")
    command_labels = [
        (rc_command.ch1, "tab:blue"),
        (rc_command.ch2, "tab:orange"),
        (rc_command.ch3, "tab:green"),
    ]
    for command, color in command_labels:
        command = np.asarray(command, dtype=float).ravel()
        axes[3].plot(rc_time, command, color=color, linewidth=0.9)
    axes[3].set_ylabel("Command\n[PWM]", fontsize=12)
    axes[3].grid(True, alpha=0.3)
    fig.supxlabel("Time [s]", fontsize=11)
    axes[3].axs[-1].legend(
        handles=[
            Line2D([0], [0], color="tab:blue", linewidth=0.9, label="Aileron"),
            Line2D([0], [0], color="tab:orange", linewidth=0.9, label="Elevator"),
            Line2D([0], [0], color="tab:green", linewidth=0.9, label="Rudder"),
        ],
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0,
        fontsize=9,
    )

    for ax in axes[:3]:
        for sub_ax in ax.axs:
            sub_ax.tick_params(
                axis="x",
                labelbottom=False,
            )

    for ax in axes:
        for sub_ax in ax.axs[1:]:
            sub_ax.tick_params(
                axis='y',
                left=False,
                labelleft=False,
            )

    base_title = "Batch Least Squares - Rotation Models"
    title_suf = f" {title_suffix}" if title_suffix else ""
    fig.suptitle(
        f"{base_title}{title_suf}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    if subtitle:
        fig.text(
            0.5,
            0.945,
            subtitle,
            ha="center",
            va="top",
            fontsize=10,
        )

    return fig, axes

def plot_ols_diagnostics(
    ols_result: OLSResult,
    *,
    windows: list[tuple[float, float]] | None = None,
    title_suffix: str | None = None,
    subtitle: str | None = None,
    output_label: str | None = None,
    output_units: str | None = None,
    regressor_names: list[str] | None = None,
    ):
    timestamps = np.asarray(ols_result.timestamps)
    measured = np.asarray(ols_result.measured_output)
    modeled = np.asarray(ols_result.modeled_output)
    modeled_ci = np.asarray(ols_result.modeled_output_ci).flatten()
    residual = np.asarray(ols_result.residual)

    parameters = np.asarray(ols_result.parameters).flatten()
    parameter_cis = np.asarray(ols_result.parameter_cis).flatten()
    vif_cods = np.asarray(ols_result.regressor_vif_cods).flatten()
    condition_numbers = np.asarray(ols_result.regressor_condition_numbers).flatten()

    correlation = np.asarray(ols_result.correlation_matrix)
    regressors =  np.asarray(ols_result.regressors)

    if windows is None:
        windows = [
            (np.min(timestamps), np.max(timestamps))
        ]
        
    if output_label is None:
        output_label = "Output"
    if output_units is None:
        output_units = ""
    else:
        output_units = f"[{output_units}]"

    fig = plt.figure(figsize=(16, 10))

    base_title = "Batch Least Squares - Extensive Results"
    title_suf = f" {title_suffix}" if title_suffix else ""
    fig.suptitle(f"{base_title}{title_suf}", fontsize=14, fontweight='bold', y=0.98)
    if subtitle:
        fig.text(
            0.5,
            0.945,
            subtitle,
            ha='center',
            va='top',
            fontsize=10,
        )

    fig.subplots_adjust(
        left=0.08,
        right=0.96,
        bottom=0.06,
        top=0.88,
        wspace=0.15,
        hspace=0.20,
    )

    gs = GridSpec(
        3, 2,
        figure=fig,
        height_ratios=[3.0, 1.0, 3.0],
        width_ratios=[1.0, 3.0],
    )

    ax_output = brokenaxes(xlims=windows, subplot_spec=gs[0, :], fig=fig, wspace=0.05)
    ax_residual = brokenaxes(xlims=windows, subplot_spec=gs[1, :], fig=fig, wspace=0.05)
    ax_scatter = fig.add_subplot(gs[2, 0])

    gs_diag = gs[2, 1].subgridspec(
        1, 2,
        width_ratios=[1.5, 1.0],
        wspace=0.15,
    )

    ax_table = fig.add_subplot(gs_diag[0, 0])
    ax_correlation = fig.add_subplot(gs_diag[0, 1])

    ax_output.plot(timestamps, measured, color="black", linewidth=1.2)
    ax_output.plot(timestamps, modeled, color="tab:blue", linewidth=1.2)
    ax_output.fill_between(
        timestamps,
        modeled - modeled_ci,
        modeled + modeled_ci,
        alpha=0.3,
        color="tab:blue",
    )
    ax_output.big_ax.legend(
        handles=[
            Line2D(
                [0], [0],
                color="black",
                linewidth=1.2,
                label="Measured",
            ),
            Patch(
                facecolor="tab:blue",
                alpha=0.3,
                label="Modeled ±2σ",
            ),
        ],
        labels=["Measured", "Modeled ±2σ"],
        loc="best",
        fontsize=9,
    )
    ax_output.set_ylabel(f"{output_label} {output_units}", fontsize=12)
    ax_output.set_xlabel("Time [s]", fontsize=11)
    ax_output.grid(True, alpha=0.3)
    r_squared_color = (
        "#C62828" if ols_result.r_squared > 1.0 else
        "#218838" if ols_result.r_squared >= 0.75 else
        "#D97706" if ols_result.r_squared >= 0.50 else
        "#C62828"
    )
    mean_squared_error_text = TextArea(
        f"MSE = {ols_result.mean_squared_error:.2e}    R$^2_{{adj}}$ = ",
        textprops=dict(fontsize=8)
    )
    r_squared_text = TextArea(
        f"{ols_result.r_squared:.2f}",
        textprops=dict(fontsize=8, color=r_squared_color)
    )
    packed_text = HPacker(
        children=[mean_squared_error_text, r_squared_text],
        align="center",
        pad=0,
        sep=0,
    )
    anchored_box = AnchoredOffsetbox(
        loc="lower right",
        child=packed_text,
        bbox_to_anchor=(0.995, 1.015),
        bbox_transform=ax_output.big_ax.transAxes,
        frameon=False,
        borderpad=0,
    )
    ax_output.big_ax.add_artist(anchored_box)
    for ax in ax_output.axs[1:]:
        ax.tick_params(
            axis='y',
            left=False,
            labelleft=False,
        )

    ax_residual.plot(timestamps, residual, color="tab:red", linewidth=1.0)
    ax_residual.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax_residual.set_ylabel(f"Residual\n{output_units}", fontsize=12)
    ax_residual.grid(True, alpha=0.3)
    for ax in ax_residual.axs:
        ax.xaxis.tick_top()
        ax.tick_params(
            axis="x",
            labeltop=False,
            labelbottom=False,
        )
    for ax in ax_residual.axs[1:]:
        ax.tick_params(
            axis='y',
            left=False,
            labelleft=False,
        )

    title_kwargs = {
        "loc": "center",
        "pad": 8,
        "fontweight": "bold",
    }

    ax_scatter.scatter(modeled, residual, s=8, alpha=0.5)
    ax_scatter.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax_scatter.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax_scatter.set_title("Residual vs. Modeled", **title_kwargs)
    ax_scatter.set_xlabel(f"Modeled {output_label} {output_units}", fontsize=12)
    ax_scatter.set_ylabel(f"Residual\n{output_units}", fontsize=12)
    ax_scatter.grid(True, alpha=0.3)
    ax_scatter.set_box_aspect(1)

    n_parameters = len(parameters)

    if regressor_names is None:
        regressor_names = [f"Regressor {i + 1}" for i in range(n_parameters)]
    elif len(regressor_names) != n_parameters:
        raise ValueError(
            f"Expected {n_parameters} regressor names, "
            f"got {len(regressor_names)}."
        )
    def format_scientific(value: float) -> str:
        return f"{value:.2e}"
    ax_table.axis("off")
    table_data = []
    for i in range(n_parameters):
        parameter = parameters[i]
        modeled_ci = parameter_cis[i]
        vif_cod = vif_cods[i] if i < len(vif_cods) else np.nan
        condition_number = condition_numbers[i] if i < len(condition_numbers) else np.nan
        parameter_text = (
            f"{format_scientific(parameter)} ± "
            f"{format_scientific(modeled_ci)}"
        )
        table_data.append([
            f"{i + 1}: ",
            regressor_names[i],
            parameter_text,
            f"{vif_cod:.3f}" if np.isfinite(vif_cod) else "N/A",
            f"{condition_number:.3g}" if np.isfinite(condition_number) else "N/A",
        ])
    table = ax_table.table(
        cellText=table_data,
        colLabels=[
            "",
            "Regressor",
            "Parameter ± 2σ",
            "COD\n(via VIF)",
            "Condition\nNumber",
        ],
        cellLoc="center",
        colLoc="center",
        colWidths=[0.05, 0.29, 0.30, 0.15, 0.21],
        loc="upper center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0)
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_height(0.15)
            continue
        if col == 3:
            value = vif_cods[row - 1]
            color = (
                "#C62828" if value < 0.0 else
                "#218838" if value <= 0.25 else
                "#D97706" if value <= 0.50 else
                "#C62828"
            )
            cell.set_text_props(color=color)
        elif col == 4:
            value = condition_numbers[row - 1]
            color = (
                "#218838" if value <= 10 else
                "#D97706" if value <= 100 else
                "#C62828"
            )
            cell.set_text_props(color=color)

    indices = np.arange(n_parameters)
    cmap = LinearSegmentedColormap.from_list(
        "correlation",
        [
            (0.0, "#B2182B"),       # -1.0: red
            (0.075, "#FFFFFF"),     # -0.9: light red
            (0.5, "#FFFFFF"),       #  0.0: white
            (0.925, "#FFFFFF"),     # +0.9: light red
            (1.0, "#B2182B"),       # +1.0: red
        ],
    )
    im = ax_correlation.imshow(correlation, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="equal")
    ax_correlation.set_title("Correlation Matrix", **title_kwargs)
    ax_correlation.set_xticks(indices)
    ax_correlation.set_yticks(indices)
    ax_correlation.set_xticklabels([str(i + 1) for i in indices])
    ax_correlation.set_yticklabels([str(i + 1) for i in indices])
    for i in range(n_parameters):
        for j in range(n_parameters):
            if i == j:
                ax_correlation.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="black", zorder=3))
            elif i < j:
                value = correlation[i, j]
                text_color = "white" if abs(value) >= 0.9 else "black"
                ax_correlation.text(j, i, f"{value:.3f}", ha="center", va="center", color=text_color, fontsize=8, zorder=4)
            else:
                x = regressors[:, j]
                y = regressors[:, i]
                inset = ax_correlation.inset_axes(
                    [
                        j / n_parameters,
                        1.0 - (i + 1.0) / n_parameters,
                        1.0 / n_parameters,
                        1.0 / n_parameters,
                    ],
                    transform=ax_correlation.transAxes,
                )
                inset.scatter(
                    x,
                    y,
                    s=2,
                    alpha=0.3,
                    color="black",
                    linewidths=0,
                    rasterized=True
                )
                inset.set_xticks([])
                inset.set_yticks([])
                inset.set_xlabel("")
                inset.set_ylabel("")
                inset.grid(False)
                for spine in inset.spines.values():
                    spine.set_visible(False)
                inset.set_facecolor("white")
    cbar = fig.colorbar(im, ax=ax_correlation, fraction=0.046, pad=0.04)
    cbar.set_ticks([-1.0, -0.9, 0.0, 0.9, 1.0])
    cbar.set_ticklabels([-1.0, -0.9, 0.0, 0.9, 1.0])

    for ax in [ax_table, ax_correlation, ax_scatter]:
        ax.title.set_position((0.5, 1.02))

    return fig, {
        "output": ax_output,
        "residual": ax_residual,
        "scatter": ax_scatter,
        "table": ax_table,
        "correlation": ax_correlation,
    }

def save_figure(
    plot_result: tuple,
    filename: str,
    *,
    directory: Path = MODEL_PLOTS / MODEL_SUBFOLDER,
    dpi: int = 300,
    ) -> None:

    fig, _ = plot_result

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        directory / f"{Path(filename).stem}.svg",
        format="svg",
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(fig)


def build_models_small(
        detrended_data,
        filtered_differed_data,
        *,
        raw_flight_data,
        filtered_data,
        trend_data,
        differed_data,
    ):

    pre_shift = select_flight_window(
        detrended_data,
        TRAINING_WINDOWS,
    )

    detrended_shift = detrended_data
    detrended_shift.gyro.gx = np.roll(detrended_shift.gyro.gx, -19, axis=0)
    detrended_shift.gyro.gy = np.roll(detrended_shift.gyro.gy, -20, axis=0)
    detrended_shift.gyro.gz = np.roll(detrended_shift.gyro.gz, -25, axis=0)
    detrended_shift.rcou.ch1 = np.roll(detrended_shift.rcou.ch1, 0, axis=0)
    detrended_shift.rcou.ch2 = np.roll(detrended_shift.rcou.ch2, 4, axis=0)
    detrended_shift.rcou.ch3 = np.roll(detrended_shift.rcou.ch3, 12, axis=0)

    detrended_train = select_flight_window(
        detrended_shift,
        TRAINING_WINDOWS,
    )
    filtered_differed_train = select_flight_window(
        filtered_differed_data,
        TRAINING_WINDOWS,
    )

    detrended_tests = select_flight_window(
        detrended_shift,
        TESTING_WINDOWS,
    )
    filtered_differed_tests = select_flight_window(
        filtered_differed_data,
        TESTING_WINDOWS,
    )

    save_figure(
        plot_output_regressor_correlation(
            detrended_train.gyro.timestamps,
            filtered_differed_train.gyro.gx,
            np.column_stack((
                detrended_train.gyro.gx,
                detrended_train.rcou.ch1,
            )),
            allow_nonuniform_sampling=True,
            max_lag_seconds=1.00,
            original_regressors=np.column_stack((
                        pre_shift.gyro.gx,
                        pre_shift.rcou.ch1,
                    )),
            title_suffix="(small roll)",
            subtitle=MODEL_SUBFOLDER,
            regressor_names=[
                "Roll Velocity",
                "Aileron"
            ]
        ),
        "cross-correlations",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )
    save_figure(
        plot_output_regressor_correlation(
            detrended_train.gyro.timestamps,
            filtered_differed_train.gyro.gy,
            np.column_stack((
                detrended_train.gyro.gy,
                detrended_train.rcou.ch2,
            )),
            allow_nonuniform_sampling=True,
            max_lag_seconds=1.00,
            original_regressors=np.column_stack((
                        pre_shift.gyro.gy,
                        pre_shift.rcou.ch2,
                    )),
            title_suffix="(small pitch)",
            subtitle=MODEL_SUBFOLDER,
            regressor_names=[
                "Pitch Velocity",
                "Elevator"
            ]
        ),
        "cross-correlations",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )
    save_figure(
        plot_output_regressor_correlation(
            detrended_train.gyro.timestamps,
            filtered_differed_train.gyro.gz,
            np.column_stack((
                detrended_train.gyro.gz,
                detrended_train.rcou.ch3,
            )),
            allow_nonuniform_sampling=True,
            max_lag_seconds=1.00,
            original_regressors=np.column_stack((
                        pre_shift.gyro.gz,
                        pre_shift.rcou.ch3,
                    )),
            title_suffix="(small yaw)",
            subtitle=MODEL_SUBFOLDER,
            regressor_names=[
                "Yaw Velocity",
                "Rudder"
            ]
        ),
        "cross-correlations",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )
    
    rol_model = train_ols_model(
        detrended_train.gyro.timestamps,
        filtered_differed_train.gyro.gx,
        np.column_stack((
            detrended_train.gyro.gx,
            detrended_train.rcou.ch1,
        )),
    )
    save_figure(
        plot_regressors(
            rol_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Roll Acceleration",
            output_yaxis=r"$\dot{p}$ [rad/s²]",
            regressor_names=[
                "Roll Velocity",
                "Aileron",
            ],
            regressor_yaxis=[
                r"$p$ [rad/s]",
                r"$\delta_a$ [PWM]",
            ]
        ),
        "training-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )
    save_figure(
        plot_ols_diagnostics(
            rol_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Roll Acceleration, $\dot{p}$",
            output_units="rad/s²",
            regressor_names=[
                "Roll Velocity",
                "Aileron",
            ],
        ),
        "training-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )

    rol_verf = evaluate_ols_model(
        detrended_tests.gyro.timestamps,
        filtered_differed_tests.gyro.gx,
        np.column_stack((
            detrended_tests.gyro.gx,
            detrended_tests.rcou.ch1,
        )),
        rol_model.parameters,
    )
    save_figure(
        plot_regressors(
            rol_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Roll Acceleration",
            output_yaxis=r"$\dot{p}$ [rad/s²]",
            regressor_names=[
                "Roll Velocity",
                "Aileron",
            ],
            regressor_yaxis=[
                r"$p$ [rad/s]",
                r"$\delta_a$ [PWM]",
            ]
        ),
        "testing-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )
    save_figure(
        plot_ols_diagnostics(
            rol_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Roll Acceleration, $\dot{p}$",
            output_units="rad/s²",
            regressor_names=[
                "Roll Velocity",
                "Aileron",
            ],
        ),
        "testing-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )

    pit_model = train_ols_model(
        detrended_train.gyro.timestamps,
        filtered_differed_train.gyro.gy,
        np.column_stack((
            detrended_train.gyro.gy,
            detrended_train.rcou.ch2,
        )),
    )
    save_figure(
        plot_regressors(
            pit_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Pitch Acceleration",
            output_yaxis=r"$\dot{q}$ [rad/s²]",
            regressor_names=[
                "Pitch Velocity",
                "Elevator",
            ],
            regressor_yaxis=[
                r"$q$ [rad/s]",
                r"$\delta_e$ [PWM]",
            ]
        ),
        "training-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )
    save_figure(
        plot_ols_diagnostics(
            pit_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Pitch Acceleration, $\dot{q}$",
            output_units="rad/s²",
            regressor_names=[
                "Pitch Velocity",
                "Elevator",
            ],
        ),
        "training-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )

    pit_verf = evaluate_ols_model(
        detrended_tests.gyro.timestamps,
        filtered_differed_tests.gyro.gy,
        np.column_stack((
            detrended_tests.gyro.gy,
            detrended_tests.rcou.ch2,
        )),
        pit_model.parameters,
    )
    save_figure(
        plot_regressors(
            pit_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Pitch Acceleration",
            output_yaxis=r"$\dot{q}$ [rad/s²]",
            regressor_names=[
                "Pitch Velocity",
                "Elevator",
            ],
            regressor_yaxis=[
                r"$q$ [rad/s]",
                r"$\delta_e$ [PWM]",
            ]
        ),
        "testing-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )
    save_figure(
        plot_ols_diagnostics(
            pit_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Pitch Acceleration, $\dot{q}$",
            output_units="rad/s²",
            regressor_names=[
                "Pitch Velocity",
                "Elevator",
            ],
        ),
        "testing-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )

    yaw_model = train_ols_model(
        detrended_train.gyro.timestamps,
        filtered_differed_train.gyro.gz,
        np.column_stack((
            detrended_train.gyro.gz,
            detrended_train.rcou.ch3,
        )),
    )
    save_figure(
        plot_regressors(
            yaw_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Yaw Acceleration",
            output_yaxis=r"$\dot{r}$ [rad/s²]",
            regressor_names=[
                "Yaw Velocity",
                "Rudder",
            ],
            regressor_yaxis=[
                r"$r$ [rad/s]",
                r"$\delta_r$ [PWM]",
            ]
        ),
        "training-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )
    save_figure(
        plot_ols_diagnostics(
            yaw_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Yaw Acceleration, $\dot{r}$",
            output_units="rad/s²",
            regressor_names=[
                "Yaw Velocity",
                "Rudder",
            ],
        ),
        "training-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )

    yaw_verf = evaluate_ols_model(
        detrended_tests.gyro.timestamps,
        filtered_differed_tests.gyro.gz,
        np.column_stack((
            detrended_tests.gyro.gz,
            detrended_tests.rcou.ch3,
        )),
        yaw_model.parameters,
    )
    save_figure(
        plot_regressors(
            yaw_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Yaw Acceleration",
            output_yaxis=r"$\dot{r}$ [rad/s²]",
            regressor_names=[
                "Yaw Velocity",
                "Rudder",
            ],
            regressor_yaxis=[
                r"$r$ [rad/s]",
                r"$\delta_r$ [PWM]",
            ]
        ),
        "testing-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )
    save_figure(
        plot_ols_diagnostics(
            yaw_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Yaw Acceleration, $\dot{r}$",
            output_units="rad/s²",
            regressor_names=[
                "Yaw Velocity",
                "Rudder",
            ],
        ),
        "testing-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )

    save_figure(
        plot_rotational_models(
            rol_model,
            pit_model,
            yaw_model,
            detrended_train.rcou,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
        ),
        "training-overview",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small",
    )
    save_figure(
        plot_rotational_models(
            rol_verf,
            pit_verf,
            yaw_verf,
            detrended_tests.rcou,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
        ),
        "testing-overview",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small",
    )


def build_models_nondim(
        detrended_data,
        filtered_differed_data,
        *,
        raw_flight_data,
        filtered_data,
        trend_data,
        differed_data,
    ):

    pre_shift = select_flight_window(
        detrended_data,
        TRAINING_WINDOWS,
    )

    detrended_shift = detrended_data
    detrended_shift.gyro.gx = np.roll(detrended_shift.gyro.gx, -19, axis=0)
    detrended_shift.gyro.gy = np.roll(detrended_shift.gyro.gy, -20, axis=0)
    detrended_shift.gyro.gz = np.roll(detrended_shift.gyro.gz, -25, axis=0)
    detrended_shift.rcou.ch1 = np.roll(detrended_shift.rcou.ch1, 0, axis=0)
    detrended_shift.rcou.ch2 = np.roll(detrended_shift.rcou.ch2, 4, axis=0)
    detrended_shift.rcou.ch3 = np.roll(detrended_shift.rcou.ch3, 12, axis=0)

    detrended_train = select_flight_window(
        detrended_shift,
        TRAINING_WINDOWS,
    )
    filtered_differed_train = select_flight_window(
        filtered_differed_data,
        TRAINING_WINDOWS,
    )

    detrended_tests = select_flight_window(
        detrended_shift,
        TESTING_WINDOWS,
    )
    filtered_differed_tests = select_flight_window(
        filtered_differed_data,
        TESTING_WINDOWS,
    )

    save_figure(
        plot_output_regressor_correlation(
            detrended_train.gyro.timestamps,
            filtered_differed_train.gyro.gx,
            np.column_stack((
                detrended_train.gyro.gx,
                detrended_train.rcou.ch1,
            )),
            allow_nonuniform_sampling=True,
            max_lag_seconds=1.00,
            original_regressors=np.column_stack((
                        pre_shift.gyro.gx,
                        pre_shift.rcou.ch1,
                    )),
            title_suffix="(small roll)",
            subtitle=MODEL_SUBFOLDER,
            regressor_names=[
                "Roll Velocity",
                "Aileron"
            ]
        ),
        "cross-correlations",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )
    save_figure(
        plot_output_regressor_correlation(
            detrended_train.gyro.timestamps,
            filtered_differed_train.gyro.gy,
            np.column_stack((
                detrended_train.gyro.gy,
                detrended_train.rcou.ch2,
            )),
            allow_nonuniform_sampling=True,
            max_lag_seconds=1.00,
            original_regressors=np.column_stack((
                        pre_shift.gyro.gy,
                        pre_shift.rcou.ch2,
                    )),
            title_suffix="(small pitch)",
            subtitle=MODEL_SUBFOLDER,
            regressor_names=[
                "Pitch Velocity",
                "Elevator"
            ]
        ),
        "cross-correlations",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )
    save_figure(
        plot_output_regressor_correlation(
            detrended_train.gyro.timestamps,
            filtered_differed_train.gyro.gz,
            np.column_stack((
                detrended_train.gyro.gz,
                detrended_train.rcou.ch3,
            )),
            allow_nonuniform_sampling=True,
            max_lag_seconds=1.00,
            original_regressors=np.column_stack((
                        pre_shift.gyro.gz,
                        pre_shift.rcou.ch3,
                    )),
            title_suffix="(small yaw)",
            subtitle=MODEL_SUBFOLDER,
            regressor_names=[
                "Yaw Velocity",
                "Rudder"
            ]
        ),
        "cross-correlations",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )
    
    rol_model = train_ols_model(
        detrended_train.gyro.timestamps,
        filtered_differed_train.gyro.gx,
        np.column_stack((
            detrended_train.gyro.gx,
            detrended_train.rcou.ch1,
        )),
    )
    save_figure(
        plot_regressors(
            rol_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Roll Acceleration",
            output_yaxis=r"$\dot{p}$ [rad/s²]",
            regressor_names=[
                "Roll Velocity",
                "Aileron",
            ],
            regressor_yaxis=[
                r"$p$ [rad/s]",
                r"$\delta_a$ [PWM]",
            ]
        ),
        "training-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )
    save_figure(
        plot_ols_diagnostics(
            rol_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Roll Acceleration, $\dot{p}$",
            output_units="rad/s²",
            regressor_names=[
                "Roll Velocity",
                "Aileron",
            ],
        ),
        "training-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )

    rol_verf = evaluate_ols_model(
        detrended_tests.gyro.timestamps,
        filtered_differed_tests.gyro.gx,
        np.column_stack((
            detrended_tests.gyro.gx,
            detrended_tests.rcou.ch1,
        )),
        rol_model.parameters,
    )
    save_figure(
        plot_regressors(
            rol_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Roll Acceleration",
            output_yaxis=r"$\dot{p}$ [rad/s²]",
            regressor_names=[
                "Roll Velocity",
                "Aileron",
            ],
            regressor_yaxis=[
                r"$p$ [rad/s]",
                r"$\delta_a$ [PWM]",
            ]
        ),
        "testing-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )
    save_figure(
        plot_ols_diagnostics(
            rol_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Roll Acceleration, $\dot{p}$",
            output_units="rad/s²",
            regressor_names=[
                "Roll Velocity",
                "Aileron",
            ],
        ),
        "testing-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "roll",
    )

    pit_model = train_ols_model(
        detrended_train.gyro.timestamps,
        filtered_differed_train.gyro.gy,
        np.column_stack((
            detrended_train.gyro.gy,
            detrended_train.rcou.ch2,
        )),
    )
    save_figure(
        plot_regressors(
            pit_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Pitch Acceleration",
            output_yaxis=r"$\dot{q}$ [rad/s²]",
            regressor_names=[
                "Pitch Velocity",
                "Elevator",
            ],
            regressor_yaxis=[
                r"$q$ [rad/s]",
                r"$\delta_e$ [PWM]",
            ]
        ),
        "training-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )
    save_figure(
        plot_ols_diagnostics(
            pit_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Pitch Acceleration, $\dot{q}$",
            output_units="rad/s²",
            regressor_names=[
                "Pitch Velocity",
                "Elevator",
            ],
        ),
        "training-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )

    pit_verf = evaluate_ols_model(
        detrended_tests.gyro.timestamps,
        filtered_differed_tests.gyro.gy,
        np.column_stack((
            detrended_tests.gyro.gy,
            detrended_tests.rcou.ch2,
        )),
        pit_model.parameters,
    )
    save_figure(
        plot_regressors(
            pit_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Pitch Acceleration",
            output_yaxis=r"$\dot{q}$ [rad/s²]",
            regressor_names=[
                "Pitch Velocity",
                "Elevator",
            ],
            regressor_yaxis=[
                r"$q$ [rad/s]",
                r"$\delta_e$ [PWM]",
            ]
        ),
        "testing-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )
    save_figure(
        plot_ols_diagnostics(
            pit_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Pitch Acceleration, $\dot{q}$",
            output_units="rad/s²",
            regressor_names=[
                "Pitch Velocity",
                "Elevator",
            ],
        ),
        "testing-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "pitch",
    )

    yaw_model = train_ols_model(
        detrended_train.gyro.timestamps,
        filtered_differed_train.gyro.gz,
        np.column_stack((
            detrended_train.gyro.gz,
            detrended_train.rcou.ch3,
        )),
    )
    save_figure(
        plot_regressors(
            yaw_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Yaw Acceleration",
            output_yaxis=r"$\dot{r}$ [rad/s²]",
            regressor_names=[
                "Yaw Velocity",
                "Rudder",
            ],
            regressor_yaxis=[
                r"$r$ [rad/s]",
                r"$\delta_r$ [PWM]",
            ]
        ),
        "training-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )
    save_figure(
        plot_ols_diagnostics(
            yaw_model,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Yaw Acceleration, $\dot{r}$",
            output_units="rad/s²",
            regressor_names=[
                "Yaw Velocity",
                "Rudder",
            ],
        ),
        "training-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )

    yaw_verf = evaluate_ols_model(
        detrended_tests.gyro.timestamps,
        filtered_differed_tests.gyro.gz,
        np.column_stack((
            detrended_tests.gyro.gz,
            detrended_tests.rcou.ch3,
        )),
        yaw_model.parameters,
    )
    save_figure(
        plot_regressors(
            yaw_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_name="Yaw Acceleration",
            output_yaxis=r"$\dot{r}$ [rad/s²]",
            regressor_names=[
                "Yaw Velocity",
                "Rudder",
            ],
            regressor_yaxis=[
                r"$r$ [rad/s]",
                r"$\delta_r$ [PWM]",
            ]
        ),
        "testing-regressors",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )
    save_figure(
        plot_ols_diagnostics(
            yaw_verf,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
            output_label=r"Yaw Acceleration, $\dot{r}$",
            output_units="rad/s²",
            regressor_names=[
                "Yaw Velocity",
                "Rudder",
            ],
        ),
        "testing-diagnostics",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small" / "yaw",
    )

    save_figure(
        plot_rotational_models(
            rol_model,
            pit_model,
            yaw_model,
            detrended_train.rcou,
            windows=TRAINING_WINDOWS,
            title_suffix="(training)",
            subtitle=MODEL_SUBFOLDER,
        ),
        "training-overview",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small",
    )
    save_figure(
        plot_rotational_models(
            rol_verf,
            pit_verf,
            yaw_verf,
            detrended_tests.rcou,
            windows=TESTING_WINDOWS,
            title_suffix="(testing)",
            subtitle=MODEL_SUBFOLDER,
        ),
        "testing-overview",
        directory= Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "small",
    )


def main():
    raw_flight_data = load_sync_data(TOPIC_DATA_FILES)
    # save_figure(
    #     plot_gyro(raw_flight_data.gyro),
    #     "gyro_raw",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )
    # save_figure(
    #     plot_rcou(raw_flight_data.rcou),
    #     "rcou_raw",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )

    ail = raw_flight_data.rcou.ch1
    elv, rud = unmix_vtail_commands(
        raw_flight_data.rcou.ch3,
        raw_flight_data.rcou.ch4,
        raw_flight_data.rcou.ch5,
        raw_flight_data.rcou.ch6,
        mixing_gain=0.5
    )
    thrust = raw_flight_data.rcou.ch8
    raw_flight_data.rcou = RCOutput(
        timestamps=raw_flight_data.rcou.timestamps,
        ch1=ail,
        ch2=elv,
        ch3=rud,
        ch4=thrust,
        ch5=np.zeros_like(ail),
        ch6=np.zeros_like(ail),
        ch7=np.zeros_like(ail),
        ch8=np.zeros_like(ail),
    )
    # save_figure(
    #     plot_commands(raw_flight_data.gyro.timestamps, ail, elv, rud, thrust),
    #     "commands_raw",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )
    # save_figure(
    #     plot_rcou(raw_flight_data.rcou),
    #     "rcou_unmixed",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )

    filtered_data = filter_flight_data(
        raw_flight_data,
        ButterworthLowPass_2Ovdt,
        ALIAS_FREQUENCY_HZ,
    )
    detrended_data = filter_flight_data(
        filtered_data,
        ButterworthHighPass_4OvdtCascaded,
        MINIMUM_FREQUENCY_HZ,
    )
    trend_data = filter_flight_data(
        filtered_data,
        ButterworthLowPass_4OvdtCascaded,
        MINIMUM_FREQUENCY_HZ,
    )
    differed_data = differentiate_flight_data(
        detrended_data,
        DIFFER_WINDOW,
        groups=("gyro",),
    )
    filtered_differed_data = filter_flight_data(
        differed_data,
        ButterworthLowPass_2Ovdt,
        ALIAS_FREQUENCY_HZ,
        groups=("gyro",),
    )
    # save_figure(
    #     plot_gyro(filtered_data.gyro),
    #     "gyro_anti_aliasing",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )
    # save_figure(
    #     plot_gyro(detrended_data.gyro),
    #     "gyro_detrended",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )
    # save_figure(
    #     plot_gyro(trend_data.gyro),
    #     "gyro_trend",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )
    # save_figure(
    #     plot_gyro(differed_data.gyro),
    #     "gyro_differed",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )
    # save_figure(
    #     plot_gyro(filtered_differed_data.gyro),
    #     "gyro_filtered",
    #     directory = Path(MODEL_PLOTS) / MODEL_SUBFOLDER / "data_processing",
    # )

    build_models_small(
        detrended_data,
        filtered_differed_data,
        raw_flight_data=raw_flight_data,
        filtered_data=filtered_data,
        trend_data=trend_data,
        differed_data=differed_data,
    )
    build_models_nondim(
        detrended_data,
        filtered_differed_data,
        raw_flight_data=raw_flight_data,
        filtered_data=filtered_data,
        trend_data=trend_data,
        differed_data=differed_data,
    )


if __name__ == "__main__":
    main()