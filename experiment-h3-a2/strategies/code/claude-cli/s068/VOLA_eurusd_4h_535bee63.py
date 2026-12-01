import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 30, "int"),
    "k_band": (1.2, 3.0, "float"),
    "hold_max": (5, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, ma_n, k_band, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    banda_inf = ma - k_band * std

    below = close < banda_inf
    below_prev = below.shift(1).fillna(False).astype(bool)

    rango = (high - low).replace(0, np.nan)
    absorcion = close >= (low + 0.25 * rango)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["banda_inf"] = banda_inf
    out["below_band"] = below
    out["below_band_prev"] = below_prev
    out["absorcion"] = absorcion
    out["atr14"] = atr
    return out


def generate_signals(df, ma_n, k_band, hold_max, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_n, k_band, hold_max, stop_atr)
    ma = ind["ma"]
    below = ind["below_band"]
    below_prev = ind["below_band_prev"]
    absorcion = ind["absorcion"]
    atr = ind["atr14"]

    valid = ma.notna() & atr.notna()

    entry_signal = below & below_prev & absorcion & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    stop_level = np.nan

    close_vals = close.values
    low_vals = low.values
    ma_vals = ma.values
    atr_vals = atr.values
    entry_signal_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_vals[i]
                stop_level = entry_low - stop_atr * atr_vals[i]
        else:
            c = close_vals[i]
            bars_held = i - entry_idx
            hit_mean = c > ma_vals[i] if not np.isnan(ma_vals[i]) else False
            hit_stop = c < stop_level if not np.isnan(stop_level) else False
            hit_time = bars_held >= hold_max

            if hit_mean or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                stop_level = np.nan

    return entries, exits