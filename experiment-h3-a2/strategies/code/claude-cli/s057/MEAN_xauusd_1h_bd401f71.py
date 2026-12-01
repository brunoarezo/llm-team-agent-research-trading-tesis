import numpy as np
import pandas as pd

PARAM_SPACE = {
    "N": (8, 40, "int"),           # ventana para rango mediano típico y SMA de referencia
    "k": (1.0, 3.5, "float"),      # múltiplo del rango mediano que define "rango extremo"
    "pos_thresh": (0.15, 0.5, "float"),  # posición máxima del cierre dentro del rango de la barra
    "H": (2, 10, "int"),           # barras máximas en posición (salida por tiempo)
    "stop_mult": (0.2, 1.0, "float"),    # múltiplo del rango mediano usado para el stop
}


def indicators(df, N, k, pos_thresh, H, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    # Rango "típico" reciente: mediana de las N barras PREVIAS (sin incluir la actual)
    median_range = bar_range.shift(1).rolling(window=N, min_periods=N).median()

    # Media móvil de N barras (incluye la barra actual, no usa futuro)
    sma_close = close.rolling(window=N, min_periods=N).mean()

    # Posición del cierre dentro del rango de la barra (0 = en el low, 1 = en el high)
    safe_range = bar_range.replace(0, np.nan)
    close_pos = (close - low) / safe_range

    # Ventana de cierre europeo: barras de 1h con timestamp 16:00 (cubren 16:00-17:00)
    in_window = pd.Series(
        (df.index.hour == 16).astype(int), index=df.index
    )

    # Umbral de rango extremo para referencia visual
    range_threshold = k * median_range

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "median_range": median_range,
            "range_threshold": range_threshold,
            "sma_close": sma_close,
            "close_pos": close_pos,
            "in_window": in_window,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, k, pos_thresh, H, stop_mult):
    ind = indicators(df, N, k, pos_thresh, H, stop_mult)

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    bar_range = ind["bar_range"].values
    median_range = ind["median_range"].values
    sma_close = ind["sma_close"].values
    close_pos = ind["close_pos"].values
    in_window = ind["in_window"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    target_level = np.nan
    stop_level = np.nan

    for i in range(n):
        # --- gestión de la posición abierta (usa solo datos hasta la barra i) ---
        if in_pos:
            bars_since_entry = i - entry_i
            hit_target = close[i] > target_level
            hit_stop = close[i] < stop_level
            hit_time = bars_since_entry >= H

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_pos = False

        # --- evaluación de nueva señal de entrada ---
        if not in_pos:
            mr = median_range[i]
            if (
                in_window[i] == 1
                and not np.isnan(mr)
                and not np.isnan(close_pos[i])
                and not np.isnan(sma_close[i])
                and bar_range[i] > k * mr
                and close_pos[i] < pos_thresh
                and close[i] < sma_close[i]
            ):
                entries[i] = True
                in_pos = True
                entry_i = i
                target_level = high[i]
                stop_level = low[i] - stop_mult * mr

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s