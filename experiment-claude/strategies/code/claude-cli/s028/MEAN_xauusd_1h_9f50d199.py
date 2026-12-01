import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 40, "int"),
    "k_band": (1.0, 3.0, "float"),
    "q_vol": (0.4, 1.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, n_ma, k_band, q_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(n_ma).mean()
    sd = close.rolling(n_ma).std()
    lower_band = ma - k_band * sd

    vol_ma = volume.rolling(n_ma).mean()
    vol_ratio = volume / vol_ma

    below_band = close < lower_band
    low_activity = vol_ratio < q_vol

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["below_band"] = below_band.astype(float)
    out["low_activity"] = low_activity.astype(float)

    return out


def generate_signals(df, n_ma, k_band, q_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(n_ma).mean()
    sd = close.rolling(n_ma).std()
    lower_band = ma - k_band * sd

    vol_ma = volume.rolling(n_ma).mean()
    vol_ratio = volume / vol_ma

    setup = (close < lower_band) & (vol_ratio < q_vol)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if setup.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            reached_mean = (not np.isnan(ma.iloc[i])) and (close.iloc[i] >= ma.iloc[i])
            timed_out = bars_held >= hold_bars
            if reached_mean or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits