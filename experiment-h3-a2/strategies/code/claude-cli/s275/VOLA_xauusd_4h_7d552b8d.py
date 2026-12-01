import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp_n": (5, 40, "int"),
    "comp_mult": (1.0, 6.0, "float"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, comp_n, comp_mult, atr_n, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range y ATR causales
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Rango de las últimas comp_n barras cerradas (incluye la barra actual,
    # es información ya disponible al cierre de esa barra)
    roll_high = high.rolling(comp_n, min_periods=comp_n).max()
    roll_low = low.rolling(comp_n, min_periods=comp_n).min()
    rng_n = roll_high - roll_low

    compression_threshold = comp_mult * atr
    compression_active = rng_n <= compression_threshold

    # Máximo de las comp_n barras PREVIAS a la actual (excluye la barra actual)
    breakout_level = roll_high.shift(1)

    # Compresión activa en la barra anterior (dato ya cerrado, sin lookahead)
    compression_prev = compression_active.shift(1).fillna(False)

    entry_signal = compression_prev & (close > breakout_level)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rng_n"] = rng_n
    out["compression_threshold"] = compression_threshold
    out["compression_active"] = compression_active.astype(float)
    out["breakout_level"] = breakout_level
    out["entry_signal"] = entry_signal.astype(float)
    return out


def generate_signals(df, comp_n, comp_mult, atr_n, stop_atr, hold_max):
    ind = indicators(df, comp_n, comp_mult, atr_n, stop_atr, hold_max)
    entry_raw = ind["entry_signal"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_price = entry_price - stop_atr * entry_atr
            target_price = entry_price + 2.0 * stop_atr * entry_atr
            if (
                close_vals[i] <= stop_price
                or close_vals[i] >= target_price
                or bars_held >= hold_max
            ):
                exits[i] = True
                in_position = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_held = 0
        else:
            if entry_raw[i] > 0.5 and not math.isnan(atr_vals[i]) and atr_vals[i] > 0:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s