import pandas as pd
import numpy as np

PARAM_SPACE = {
    "contraccion_n": (3, 15, "int"),
    "atr_pct": (10.0, 60.0, "float"),
    "salida_n": (3, 20, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, contraccion_n, atr_pct, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de cada barra y mínimo de rango de las N barras estrictamente
    # previas (no incluye la barra actual -> sin look-ahead).
    rng = high - low
    min_range_prev = rng.rolling(contraccion_n).min().shift(1)
    compression_bar = rng < min_range_prev

    # ATR(20) clásico, causal.
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    # Percentil causal del ATR actual dentro de las últimas 200 barras
    # (solo usa la ventana pasada+actual, nunca datos futuros).
    def _pct_rank(x):
        return (x < x[-1]).sum() / len(x) * 100.0

    atr_percentile = atr.rolling(200).apply(_pct_rank, raw=True)
    low_vol = atr_percentile < atr_pct

    # Máximo del bloque de contraccion_n barras que termina en la barra
    # actual: nivel de ruptura candidato cuando hay compresión + baja vol.
    block_high = high.rolling(contraccion_n).max()
    breakout_level_raw = block_high.where(compression_bar & low_vol)
    breakout_level = breakout_level_raw.ffill()

    # Canal de salida: mínimo de las salida_n barras previas (trailing stop).
    channel_low = low.rolling(salida_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["min_range_prev"] = min_range_prev
    out["compression_bar"] = compression_bar.astype(float)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["low_vol"] = low_vol.astype(float)
    out["breakout_level"] = breakout_level
    out["channel_low"] = channel_low
    return out


def generate_signals(df, contraccion_n, atr_pct, salida_n, hold_max):
    ind = indicators(df, contraccion_n, atr_pct, salida_n, hold_max)
    close = df["close"]

    breakout_level = ind["breakout_level"]
    channel_low = ind["channel_low"]

    # Ruptura alcista: cierre por encima del nivel fijado por el bloque de
    # compresión. Como close <= high de la propia barra, esta condición
    # nunca puede dispararse en la misma barra que fija el nivel: solo en
    # barras posteriores.
    raw_entry = (close > breakout_level).fillna(False).values
    channel_low_arr = channel_low.values
    close_arr = close.values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_signal = False

            cl = channel_low_arr[i]
            if not np.isnan(cl) and close_arr[i] < cl:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits