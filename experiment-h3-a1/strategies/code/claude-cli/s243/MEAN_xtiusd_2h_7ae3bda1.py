import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_sigma": (1.5, 3.5, "float"),
    "seq_n": (2, 8, "int"),
    "stop_sigma": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_n, k_sigma, seq_n, stop_sigma, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sd = close.rolling(ma_n, min_periods=ma_n).std()

    lower_band = ma - k_sigma * sd
    stop_band = ma - (k_sigma + stop_sigma) * sd

    down_bar = (close < open_).astype(float)
    seq_down_count = down_bar.rolling(seq_n, min_periods=seq_n).sum()
    is_seq_down = seq_down_count >= seq_n

    vol_seq_mean = volume.rolling(seq_n, min_periods=seq_n).mean()
    vol_ma_prev_mean = volume.shift(seq_n).rolling(ma_n, min_periods=ma_n).mean()

    activity_contraction = vol_seq_mean < vol_ma_prev_mean

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["seq_down_count"] = seq_down_count
    out["is_seq_down"] = is_seq_down
    out["vol_seq_mean"] = vol_seq_mean
    out["vol_ma_prev_mean"] = vol_ma_prev_mean
    out["activity_contraction"] = activity_contraction
    out["close_below_band"] = close < lower_band

    return out


def generate_signals(df, ma_n, k_sigma, seq_n, stop_sigma, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, k_sigma, seq_n, stop_sigma, hold_max)

    valid = ind["ma"].notna() & ind["sd"].notna() & ind["vol_ma_prev_mean"].notna()

    entries_raw = (
        ind["close_below_band"]
        & ind["is_seq_down"]
        & ind["activity_contraction"]
        & valid
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    ma_vals = ind["ma"].values
    stop_vals = ind["stop_band"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cross_above_ma = (not np.isnan(ma_vals[i])) and close_vals[i] > ma_vals[i]
            invalidated = (not np.isnan(stop_vals[i])) and close_vals[i] < stop_vals[i]
            time_stop = bars_held >= hold_max

            if cross_above_ma or invalidated or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits