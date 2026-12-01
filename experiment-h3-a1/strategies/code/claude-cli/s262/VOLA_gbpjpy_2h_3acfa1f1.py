import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "c": (4, 20, "int"),
    "L": (30, 150, "int"),
    "q": (0.10, 0.45, "float"),
    "ma_n": (10, 80, "int"),
    "atr_k": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, c, L, q, ma_n, atr_k):
    tr = _true_range(df)

    # ATR de c barras, usando solo barras ya cerradas (sin la actual incluida
    # de forma anticipada: rolling estándar es causal, min_periods evita NaN largos)
    atr_c = tr.rolling(window=c, min_periods=c).mean()

    # Percentil rolling del ATR actual dentro de su propia historia de L barras
    # (incluye la barra actual, causal por construcción de rolling estándar)
    def _rolling_rank_pct(x):
        last = x[-1]
        return (x <= last).sum() / len(x)

    atr_percentile = atr_c.rolling(window=L, min_periods=L).apply(
        _rolling_rank_pct, raw=True
    )

    # Máximo del cierre de las c barras de compresión (barras ya cerradas)
    rolling_high_c = df["high"].rolling(window=c, min_periods=c).max()

    # Media móvil de estructura
    ma = df["close"].rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_c"] = atr_c
    out["atr_percentile"] = atr_percentile
    out["rolling_high_c"] = rolling_high_c
    out["ma_n"] = ma
    out["compression"] = (atr_percentile <= q).astype(float)
    out["breakout"] = (df["close"] > rolling_high_c.shift(1)).astype(float)
    out["above_ma"] = (df["close"] > ma).astype(float)
    return out


def generate_signals(df, c, L, q, ma_n, atr_k):
    ind = indicators(df, c, L, q, ma_n, atr_k)

    compression = ind["atr_percentile"] <= q
    breakout = df["close"] > ind["rolling_high_c"].shift(1)
    above_ma = df["close"] > ind["ma_n"]

    valid = ind["atr_percentile"].notna() & ind["rolling_high_c"].notna() & ind["ma_n"].notna()

    entries = (compression & breakout & above_ma & valid).fillna(False)

    # --- Gestión de salida: stop, objetivo o tiempo máximo ---
    atr_at_entry = ind["atr_c"]
    n = len(df)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    entries_arr = entries.values
    atr_arr = atr_at_entry.values

    exits = np.zeros(n, dtype=bool)

    hold_max = max(2 * c, 10)  # derivado de c, no es un parámetro libre adicional

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    target_price = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            hit_stop = low[i] <= stop_price
            hit_target = high[i] >= target_price
            time_up = bars_in_pos >= hold_max
            if hit_stop or hit_target or time_up:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                target_price = np.nan
                bars_in_pos = 0

        if (not in_position) and entries_arr[i] and not math.isnan(atr_arr[i]) and atr_arr[i] > 0:
            # La entrada real ocurre en la apertura de la barra siguiente,
            # aquí solo marcamos el estado de posición para el cálculo de salidas
            # usando el ATR conocido en el momento de la señal (barra cerrada).
            in_position = True
            entry_price = close[i]
            stop_price = entry_price - atr_k * atr_arr[i]
            target_price = entry_price + 2 * atr_k * atr_arr[i]
            bars_in_pos = 0

    exits_series = pd.Series(exits, index=df.index)

    return entries, exits_series