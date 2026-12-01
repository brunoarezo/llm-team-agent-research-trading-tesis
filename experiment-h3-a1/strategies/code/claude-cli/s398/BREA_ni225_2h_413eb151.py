import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (8, 50, "int"),
    "mult_actividad": (0.8, 2.5, "float"),
    "filtro_tendencia": (30, 300, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, donchian_n, mult_actividad, filtro_tendencia, hold_max):
    close = df["close"]
    volume = df["volume"]

    donchian_n = int(donchian_n)
    filtro_tendencia = int(filtro_tendencia)
    hold_max = int(hold_max)

    # Máximo de los cierres de las donchian_n barras ANTERIORES (excluye actual)
    rolling_max_close_prev = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    # Mínimo de los cierres de las donchian_n/2 barras anteriores (salida)
    half_n = max(1, donchian_n // 2)
    rolling_min_close_prev_half = close.shift(1).rolling(window=half_n, min_periods=half_n).min()

    # Mediana de volumen de las donchian_n barras anteriores (excluye actual)
    median_volume_prev = volume.shift(1).rolling(window=donchian_n, min_periods=donchian_n).median()

    # Ratio de actividad: volumen actual vs mediana previa
    activity_ratio = volume / median_volume_prev

    # Media móvil de tendencia de fondo
    trend_ma = close.rolling(window=filtro_tendencia, min_periods=filtro_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_max_close_prev"] = rolling_max_close_prev
    out["rolling_min_close_prev_half"] = rolling_min_close_prev_half
    out["median_volume_prev"] = median_volume_prev
    out["activity_ratio"] = activity_ratio
    out["trend_ma"] = trend_ma
    out["close"] = close
    return out


def generate_signals(df, donchian_n, mult_actividad, filtro_tendencia, hold_max):
    ind = indicators(df, donchian_n, mult_actividad, filtro_tendencia, hold_max)
    close = df["close"]

    breakout_up = close > ind["rolling_max_close_prev"]
    activity_ok = ind["activity_ratio"] > mult_actividad
    trend_ok = close > ind["trend_ma"]

    entries_raw = breakout_up & activity_ok & trend_ok
    entries_raw = entries_raw.fillna(False)

    breakdown = close < ind["rolling_min_close_prev_half"]
    breakdown = breakdown.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    hold_max_i = int(hold_max)

    entries_arr = entries_raw.to_numpy()
    breakdown_arr = breakdown.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_signal = breakdown_arr[i] or (bars_in_position >= hold_max_i)
            if exit_signal:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits