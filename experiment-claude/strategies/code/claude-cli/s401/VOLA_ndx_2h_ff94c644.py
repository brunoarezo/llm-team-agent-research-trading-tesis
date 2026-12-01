import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 40, "int"),
    "compression_ratio": (0.4, 0.95, "float"),
    "trend_ma": (20, 250, "int"),
    "hold_bars": (3, 60, "int"),
}


def _atr(df, window):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, atr_window, compression_ratio, trend_ma, hold_bars):
    close = df["close"]

    atr_short = _atr(df, atr_window)
    atr_long = _atr(df, atr_window * 4)
    atr_ratio = atr_short / atr_long

    ma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["atr_ratio"] = atr_ratio
    out["trend_ma"] = ma
    out["above_trend"] = close > ma
    out["compressed"] = atr_ratio < compression_ratio
    return out


def generate_signals(df, atr_window, compression_ratio, trend_ma, hold_bars):
    ind = indicators(df, atr_window, compression_ratio, trend_ma, hold_bars)

    raw_entry = ind["compressed"] & ind["above_trend"]
    raw_entry = raw_entry.fillna(False)

    # Entrada en la barra siguiente al cierre que cumple la condición.
    entry_signal = raw_entry.shift(1).fillna(False)

    expansion = (ind["atr_short"] >= ind["atr_long"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_signal.to_numpy()
    expansion_vals = expansion.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if expansion_vals[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits