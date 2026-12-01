import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_contract": (3, 10, "int"),
    "lookback": (10, 60, "int"),
    "contract_ratio": (0.5, 1.0, "float"),
    "hold_max": (5, 40, "int"),
    "exit_ma": (5, 40, "int"),
}


def indicators(df, n_contract, lookback, contract_ratio, hold_max, exit_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rng = high - low

    # Media de rango de las n_contract barras (incluida la actual)
    recent_range_mean = rng.rolling(window=n_contract).mean()

    # Media de rango de las 'lookback' barras previas a la ventana reciente
    prior_range_mean = rng.shift(n_contract).rolling(window=lookback).mean()

    # Ratio de contracción: recent vs prior
    range_contraction_ratio = recent_range_mean / prior_range_mean

    # Secuencia estrictamente decreciente de rango dentro de la ventana de n_contract barras
    rng_diff = rng.diff()
    is_decreasing = rng_diff < 0
    strictly_decreasing_run = (
        is_decreasing.rolling(window=n_contract - 1).sum() == (n_contract - 1)
    )

    # Cierre actual vs cierre de hace n_contract barras
    close_change_n = close - close.shift(n_contract)

    # High/low de la ventana de n_contract barras (incluida actual), sin mirar al futuro
    window_high = high.rolling(window=n_contract).max()
    window_low = low.rolling(window=n_contract).min()
    window_range = window_high - window_low
    window_midpoint = (window_high + window_low) / 2.0

    # Posición del cierre dentro del rango de la ventana (0 = en el low, 1 = en el high)
    close_position_in_range = (close - window_low) / window_range

    # Media móvil usada como referencia de salida
    exit_moving_average = close.rolling(window=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["recent_range_mean"] = recent_range_mean
    out["prior_range_mean"] = prior_range_mean
    out["range_contraction_ratio"] = range_contraction_ratio
    out["strictly_decreasing_run"] = strictly_decreasing_run.astype(float)
    out["close_change_n"] = close_change_n
    out["window_high"] = window_high
    out["window_low"] = window_low
    out["window_midpoint"] = window_midpoint
    out["close_position_in_range"] = close_position_in_range
    out["exit_moving_average"] = exit_moving_average

    return out


def generate_signals(df, n_contract, lookback, contract_ratio, hold_max, exit_ma):
    ind = indicators(df, n_contract, lookback, contract_ratio, hold_max, exit_ma)
    close = df["close"]

    contraction_condition = (
        (ind["strictly_decreasing_run"] == 1.0)
        | (ind["range_contraction_ratio"] < contract_ratio)
    )
    lower_close_condition = ind["close_change_n"] < 0
    lower_third_condition = ind["close_position_in_range"] <= (1.0 / 3.0)

    entries_raw = (
        contraction_condition
        & lower_close_condition
        & lower_third_condition
        & ind["range_contraction_ratio"].notna()
        & ind["close_change_n"].notna()
        & ind["close_position_in_range"].notna()
    )

    # Entrada en la apertura de la barra siguiente -> la señal se marca en la
    # barra actual pero solo puede materializarse en la siguiente, así que
    # desplazamos la condición evaluada un paso hacia adelante en el tiempo
    # de disponibilidad (shift positivo, no futuro).
    entries = entries_raw.shift(1).fillna(False).astype(bool)

    exit_cross_ma = close > ind["exit_moving_average"]
    exit_recover_midpoint = close > ind["window_midpoint"]

    exit_condition_raw = (exit_cross_ma | exit_recover_midpoint).fillna(False)

    # Contador de barras en posición para la salida por tiempo máximo (hold_max)
    n = len(df)
    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_condition_raw.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_signal_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits