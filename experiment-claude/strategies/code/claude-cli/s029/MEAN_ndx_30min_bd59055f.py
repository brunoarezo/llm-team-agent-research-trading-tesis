import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "percentil_entrada": (0.02, 0.20, "float"),
    "q_tics": (1.2, 4.0, "float"),
    "n_salida": (5, 30, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_rango, percentil_entrada, q_tics, n_salida, hold_bars):
    n_rango = int(n_rango)
    n_salida = int(n_salida)
    hold_bars = int(hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_low = low.rolling(n_rango, min_periods=n_rango).min()
    range_high = high.rolling(n_rango, min_periods=n_rango).max()
    range_span = (range_high - range_low)

    # Posicion relativa del cierre dentro del rango [0, 1]. Evita division por cero.
    close_pct = (close - range_low) / range_span.replace(0.0, np.nan)

    vol_mean = volume.rolling(n_rango, min_periods=n_rango).mean()
    vol_ratio = volume / vol_mean.replace(0.0, np.nan)

    sma_salida = close.rolling(n_salida, min_periods=n_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["range_low"] = range_low
    out["range_high"] = range_high
    out["close_pct"] = close_pct
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["sma_salida"] = sma_salida
    out["umbral_percentil"] = percentil_entrada
    out["umbral_tics"] = q_tics
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, n_rango, percentil_entrada, q_tics, n_salida, hold_bars):
    n_rango = int(n_rango)
    n_salida = int(n_salida)
    hold_bars = int(hold_bars)

    ind = indicators(df, n_rango, percentil_entrada, q_tics, n_salida, hold_bars)
    close = df["close"]

    close_pct = ind["close_pct"]
    vol_ratio = ind["vol_ratio"]
    sma_salida = ind["sma_salida"]

    raw_entry = (close_pct <= percentil_entrada) & (vol_ratio >= q_tics)
    raw_entry = raw_entry.fillna(False).to_numpy(dtype=bool)

    close_vals = close.to_numpy(dtype=float)
    sma_vals = sma_salida.to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            reached_target = (not math.isnan(sma_vals[i])) and (close_vals[i] > sma_vals[i])
            timed_out = bars_held >= hold_bars
            if reached_target or timed_out:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits