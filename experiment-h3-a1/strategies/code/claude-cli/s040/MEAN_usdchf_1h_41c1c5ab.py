import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_sd": (1.0, 3.5, "float"),
    "pct_vol": (0.60, 0.95, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_ma, k_sd, pct_vol, hold_max):
    close = df["close"]
    volume = df["volume"]
    low = df["low"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    sd = close.rolling(window=n_ma, min_periods=n_ma).std()
    lower_band = ma - k_sd * sd

    vol_rank = volume.rolling(window=n_ma, min_periods=n_ma).apply(
        lambda x: (x.iloc[-1] > x).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=False,
    )

    dist_to_low = close - low

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["vol_rank"] = vol_rank
    out["dist_to_low"] = dist_to_low
    out["pct_vol_threshold"] = pct_vol
    return out


def generate_signals(df, n_ma, k_sd, pct_vol, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, k_sd, pct_vol, hold_max)

    below_band = close < ind["lower_band"]
    vol_spike = ind["vol_rank"] >= pct_vol
    close_above_low = ind["dist_to_low"] > 0

    entries_raw = below_band & vol_spike & close_above_low
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    ma_values = ind["ma"].values
    close_values = close.values
    entries_raw_values = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_values[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            ma_i = ma_values[i]
            reverted = (not np.isnan(ma_i)) and (close_values[i] >= ma_i)
            timed_out = (i - entry_idx) >= hold_max
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits