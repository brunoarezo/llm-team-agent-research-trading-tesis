import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_range": (1.0, 3.0, "float"),
    "ma_n": (10, 60, "int"),
    "band_k": (0.5, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, k_range, ma_n, band_k, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    range_bar = high - low
    is_bear_expansion = (close < open_) & (range_bar > k_range * atr)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - band_k * std

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_bar"] = range_bar
    out["is_bear_expansion"] = is_bear_expansion.astype(float)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["close"] = close
    return out


def generate_signals(df, atr_n, k_range, ma_n, band_k, hold_max):
    ind = indicators(df, atr_n, k_range, ma_n, band_k, hold_max)

    close = df["close"]

    double_expansion = ind["is_bear_expansion"].astype(bool) & ind[
        "is_bear_expansion"
    ].astype(bool).shift(1).fillna(False)

    below_band = close < ind["lower_band"]

    entry_condition = (double_expansion & below_band).shift(1).fillna(False)

    entries = entry_condition.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    ma_vals = ind["ma"].values
    atr_vals = ind["atr"].values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (
                not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]
            )
            hit_time = bars_held >= hold_max
            hit_stop = (
                not np.isnan(entry_atr)
                and close_vals[i] < entry_price - 2.0 * entry_atr
            )
            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            entry_atr = atr_vals[i] if i < len(atr_vals) else np.nan

    return entries, exits