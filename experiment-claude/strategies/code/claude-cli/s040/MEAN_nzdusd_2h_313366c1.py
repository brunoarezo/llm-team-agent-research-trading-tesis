import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (10, 40, "int"),
    "k_sigma": (1.2, 3.0, "float"),
    "hold_bars": (5, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, n_ma, k_sigma, hold_bars, stop_atr):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(n_ma).mean()
    std = close.rolling(n_ma).std()
    lower_band = ma - k_sigma * std

    vol_ma = volume.rolling(n_ma).mean()
    vol_prev = volume.shift(1)

    rolling_low = low.rolling(n_ma).min()

    prev_close = close.shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = true_range.rolling(20).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["volume"] = volume
    out["vol_prev"] = vol_prev
    out["vol_ma"] = vol_ma
    out["rolling_low"] = rolling_low
    out["atr20"] = atr20
    return out


def generate_signals(df, n_ma, k_sigma, hold_bars, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_ma, k_sigma, hold_bars, stop_atr)

    below_band = close < ind["lower_band"]
    tick_activity_falling = (ind["volume"] < ind["vol_prev"]) & (ind["volume"] < ind["vol_ma"])
    not_structural_break = low >= ind["rolling_low"]

    valid = ind["ma"].notna() & ind["std"].notna() & ind["vol_ma"].notna() & ind["atr20"].notna()

    entries = below_band & tick_activity_falling & not_structural_break & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close_vals = close.values
    low_vals = low.values
    ma_vals = ind["ma"].values
    atr_vals = ind["atr20"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * atr_vals[entry_idx]

            recovered_ma = (not np.isnan(ma_vals[i])) and close_vals[i] >= ma_vals[i]
            timed_out = bars_held >= hold_bars
            stopped_out = (not np.isnan(stop_level)) and close_vals[i] < stop_level

            if recovered_ma or timed_out or stopped_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    return entries, exits