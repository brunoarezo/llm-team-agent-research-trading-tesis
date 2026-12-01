import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (1, 8, "int"),
    "umbral_ret": (0.3, 3.0, "float"),
    "n": (5, 30, "int"),
    "mult_vol": (1.1, 3.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_ret, umbral_ret, n, mult_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    vol_ma = volume.rolling(window=n, min_periods=n).mean()
    vol_ratio = volume / vol_ma

    close_ref = close.shift(n_ret)
    drop_pct = (close_ref - close) / close_ref
    threshold_pct = umbral_ret * (atr / close)

    range_current = high - low
    range_prev = range_current.shift(1)
    range_ratio = range_current / range_prev.replace(0, np.nan)

    denom = (high - low).replace(0, np.nan)
    close_pos = (close - low) / denom

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["drop_pct"] = drop_pct
    out["threshold_pct"] = threshold_pct
    out["range_current"] = range_current
    out["range_prev"] = range_prev
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    return out


def generate_signals(df, n_ret, umbral_ret, n, mult_vol, hold_max):
    ind = indicators(df, n_ret, umbral_ret, n, mult_vol, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_current = high - low
    range_prev = range_current.shift(1)

    cond_drop = ind["drop_pct"] > ind["threshold_pct"]
    cond_vol = ind["vol_ratio"] > mult_vol
    cond_range = range_current < range_prev
    cond_close_upper = (close - low) > 0.5 * (high - low)

    raw_signal = (cond_drop & cond_vol & cond_range & cond_close_upper)
    raw_signal = raw_signal.fillna(False).to_numpy(dtype=bool)

    n_bars = len(df)
    close_vals = close.to_numpy(dtype=float)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    ref_level = np.nan
    bars_held = 0

    for i in range(1, n_bars):
        if not in_position:
            if raw_signal[i - 1]:
                entries[i] = True
                in_position = True
                ref_level = close_vals[i - 1]
                bars_held = 0
        else:
            bars_held += 1
            if close_vals[i] > ref_level or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                ref_level = np.nan

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits