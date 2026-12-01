import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (10, 60, "int"),      # ventana para el rango medio (compresión/expansión)
    "k_entry": (0.3, 0.9, "float"),  # umbral de compresión: rango_prev < k_entry * rango_medio_prev
    "m_trend": (20, 100, "int"),     # ventana de la media móvil de tendencia larga
    "hold_bars": (2, 20, "int"),     # barras máximas en posición
    "k_exit": (1.2, 3.0, "float"),   # umbral de expansión que fuerza salida anticipada
}


def indicators(df, n_range, k_entry, m_trend, hold_bars, k_exit):
    rng = df["high"] - df["low"]
    avg_range = rng.rolling(window=n_range, min_periods=n_range).mean()
    ma_close = df["close"].rolling(window=m_trend, min_periods=m_trend).mean()
    compression_ratio = rng / avg_range
    trend_gap = df["close"] - ma_close

    out = pd.DataFrame(
        {
            "range": rng,
            "avg_range": avg_range,
            "ma_close": ma_close,
            "compression_ratio": compression_ratio,
            "trend_gap": trend_gap,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_range, k_entry, m_trend, hold_bars, k_exit):
    ind = indicators(df, n_range, k_entry, m_trend, hold_bars, k_exit)

    # Todo se evalúa sobre la barra previa ya cerrada (shift(1)): la entrada
    # se produce en la apertura de la barra actual usando información
    # exclusivamente pasada.
    rng_prev = ind["range"].shift(1)
    avg_range_prev = ind["avg_range"].shift(1)
    close_prev = df["close"].shift(1)
    ma_prev = ind["ma_close"].shift(1)

    compression_ok = rng_prev < (k_entry * avg_range_prev)
    trend_ok = close_prev > ma_prev
    raw_entry = (compression_ok & trend_ok).fillna(False).to_numpy(dtype=bool)

    expansion_ok = (rng_prev > (k_exit * avg_range_prev)).fillna(False)
    expansion_arr = expansion_ok.to_numpy(dtype=bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if expansion_arr[i] or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                bars_held = 0
        if (not in_position) and raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits