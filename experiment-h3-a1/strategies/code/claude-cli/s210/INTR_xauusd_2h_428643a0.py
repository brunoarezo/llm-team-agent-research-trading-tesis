import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (10, 18, "int"),     # hora UTC objetivo del solapamiento Londres-NY
    "prev_n": (2, 8, "int"),             # nº de barras 2h previas usadas para medir el rango de arranque
    "rango_mult": (0.5, 1.8, "float"),   # umbral: rango reciente < rango_mult * media histórica del rango
    "tendencia_n": (5, 30, "int"),       # nº de cierres 2h para la media móvil de tendencia
    "hold_bars": (1, 6, "int"),          # nº de barras 2h que se mantiene la posición
}

_MEAN_WINDOW = 240  # ventana aprox. de 20 días en barras de 2h (24h/2h * 20 = 240)


def _hour_match(index, hora_entrada):
    """
    Compara la hora de apertura de cada barra con hora_entrada, con tolerancia
    de +-1 hora para no depender de si la rejilla de barras de 2h empieza en
    horas pares o impares (evita que el filtro de hora no encaje nunca con
    los timestamps reales de los datos).
    """
    hour = pd.Series(index.hour, index=index).astype(float)
    target = float(hora_entrada)
    diff = (hour - target) % 24
    diff = np.minimum(diff, 24 - diff)
    return diff <= 1.0


def indicators(df, hora_entrada, prev_n, rango_mult, tendencia_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Todo lo usado para decidir la barra t se calcula con información
    # hasta t-1 (barras ya cerradas): se desplaza una posición.
    last_close = close.shift(1)

    ma_trend = close.rolling(tendencia_n, min_periods=tendencia_n).mean().shift(1)

    roll_high = high.rolling(prev_n, min_periods=prev_n).max()
    roll_low = low.rolling(prev_n, min_periods=prev_n).min()
    range_recent = (roll_high - roll_low) / close
    range_recent = range_recent.shift(1)

    range_mean_20d = range_recent.rolling(_MEAN_WINDOW, min_periods=20).mean().shift(1)

    hour_match = _hour_match(df.index, hora_entrada).astype(float)

    out = pd.DataFrame(
        {
            "last_close": last_close,
            "ma_trend": ma_trend,
            "range_recent": range_recent,
            "range_mean_20d": range_mean_20d,
            "range_threshold": rango_mult * range_mean_20d,
            "hour_match": hour_match,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, prev_n, rango_mult, tendencia_n, hold_bars):
    ind = indicators(df, hora_entrada, prev_n, rango_mult, tendencia_n, hold_bars)

    cond_hour = ind["hour_match"] > 0
    cond_rango = ind["range_recent"] < ind["range_threshold"]
    cond_tendencia = ind["last_close"] > ind["ma_trend"]

    raw_entry = (cond_hour & cond_rango & cond_tendencia).fillna(False)

    low = df["low"].values
    close = df["close"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    bars_since_entry = 0
    entry_low = -np.inf

    raw_entry_vals = raw_entry.values

    for i in range(n):
        if position_open:
            bars_since_entry += 1
            if close[i] < entry_low or bars_since_entry >= hold_bars:
                exits[i] = True
                position_open = False
                entry_low = -np.inf
                bars_since_entry = 0
            continue

        if raw_entry_vals[i]:
            entries[i] = True
            position_open = True
            entry_low = low[i]
            bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits