import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (60, 180, "int"),
    "pull_len": (8, 24, "int"),
    "pull_pct": (0.2, 0.4, "float"),
    "atr_stop": (1.5, 3.0, "float"),
    "hold_max": (12, 30, "int"),
}

# Constantes fijas no-libres (no escalan posición, solo definen la forma de
# la señal; se fijan a valores centrales razonables del rango original
# sugerido para no exceder el máximo de 5 parámetros libres).
_ATR_WINDOW = 30
_RANGE_MULT = 1.0


def indicators(df, trend_len, pull_len, pull_pct, atr_stop, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(trend_len).mean()
    half = max(1, trend_len // 2)
    sma_prev = sma.shift(half)
    sma_slope = sma - sma_prev

    rolling_high = high.rolling(pull_len).max()
    rolling_low = low.rolling(pull_len).min()
    range_width = rolling_high - rolling_low
    pull_level = rolling_low + pull_pct * range_width

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(_ATR_WINDOW).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_slope"] = sma_slope
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["pull_level"] = pull_level
    out["true_range"] = true_range
    out["atr"] = atr
    out["dist_to_stop"] = close - atr_stop * atr
    return out


def generate_signals(df, trend_len, pull_len, pull_pct, atr_stop, hold_max):
    ind = indicators(df, trend_len, pull_len, pull_pct, atr_stop, hold_max)
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_up = close > ind["sma"]
    slope_up = ind["sma_slope"] > 0
    pullback = close <= ind["pull_level"]
    ordered = ind["true_range"] < (_RANGE_MULT * ind["atr"])

    entry_cond = (trend_up & slope_up & pullback & ordered).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    target_level = np.nan

    rolling_high_vals = ind["rolling_high"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()
    entry_ok = entry_cond.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_ok[i] and not np.isnan(rolling_high_vals[i]) and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                stop_level = close_vals[i] - atr_stop * atr_vals[i]
                target_level = rolling_high_vals[i]
        else:
            bars_held = i - entry_idx
            c = close_vals[i]
            if c > target_level or c < stop_level or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits