import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "band_k": (0.8, 3.0, "float"),
    "trend_max": (0.3, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, ma_n, atr_n, band_k, trend_max, hold_max):
    close = df["close"]
    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    atr = _atr(df, atr_n)

    dist = (ma - close) / atr
    ma_shifted = ma.shift(ma_n)
    trend_strength = (ma - ma_shifted).abs() / atr

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["dist_atr"] = dist
    out["trend_strength"] = trend_strength
    return out


def generate_signals(df, ma_n, atr_n, band_k, trend_max, hold_max):
    ind = indicators(df, ma_n, atr_n, band_k, trend_max, hold_max)
    close = df["close"]
    ma = ind["ma"]
    dist = ind["dist_atr"]
    trend_strength = ind["trend_strength"]

    valid = ma.notna() & ind["atr"].notna() & trend_strength.notna()

    raw_entry = valid & (dist > band_k) & (trend_strength < trend_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_signal = (not np.isnan(ma_vals[i]) and close_vals[i] >= ma_vals[i]) or (
                bars_in_trade >= hold_max
            )
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits