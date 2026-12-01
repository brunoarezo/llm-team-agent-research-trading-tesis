import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_corto": (3, 15, "int"),
    "atr_largo": (50, 300, "int"),
    "pct": (5.0, 30.0, "float"),
    "rango_n": (5, 40, "int"),
    "hold_max": (4, 60, "int"),
}

# Ventana horaria fija (UTC) previa a la apertura de Londres: no es un
# parámetro libre porque forma parte de la tesis (mecanismo de inventario
# ligado al horario de Londres), no de algo a optimizar.
_HORA_INI = 6
_HORA_FIN = _HORA_INI + 4


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _percentile_rank(window):
    # Percentil (0-100) del último valor de la ventana dentro de la propia
    # ventana: causal, sin usar ningún estadístico de la serie completa.
    last = window[-1]
    if np.isnan(last):
        return np.nan
    valid = window[~np.isnan(window)]
    if valid.size == 0:
        return np.nan
    return 100.0 * (valid <= last).sum() / valid.size


def indicators(df, atr_corto, atr_largo, pct, rango_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)
    atr_corto_v = tr.rolling(atr_corto, min_periods=atr_corto).mean()

    atr_percentil = atr_corto_v.rolling(atr_largo, min_periods=atr_largo).apply(
        _percentile_rank, raw=True
    )

    # Máximo/mínimo de las rango_n barras PREVIAS a la barra actual
    # (shift(1) antes del rolling => nunca incluye la barra actual).
    range_high = high.shift(1).rolling(rango_n, min_periods=rango_n).max()
    range_low = low.shift(1).rolling(rango_n, min_periods=rango_n).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto"] = atr_corto_v
    out["atr_percentil"] = atr_percentil
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["hora"] = df.index.hour.to_numpy()
    return out


def generate_signals(df, atr_corto, atr_largo, pct, rango_n, hold_max):
    ind = indicators(df, atr_corto, atr_largo, pct, rango_n, hold_max)
    close = df["close"].to_numpy()

    hora = ind["hora"].to_numpy()
    ventana = (hora >= _HORA_INI) & (hora < _HORA_FIN)

    contraccion = (ind["atr_percentil"] < pct).to_numpy()
    ruptura = (df["close"] > ind["range_high"]).to_numpy()

    señal = contraccion & ruptura & ventana
    range_low_v = ind["range_low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            fallo_ruptura = (not np.isnan(stop_level)) and (close[i] < stop_level)
            if bars_held >= hold_max or fallo_ruptura:
                exits[i] = True
                in_position = False
                bars_held = 0
                stop_level = np.nan
        else:
            # Señal detectada al cierre de la barra i-1 -> entrada en la
            # apertura de la barra i (la siguiente).
            if i > 0 and señal[i - 1] and not np.isnan(range_low_v[i - 1]):
                entries[i] = True
                in_position = True
                bars_held = 0
                stop_level = range_low_v[i - 1]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits