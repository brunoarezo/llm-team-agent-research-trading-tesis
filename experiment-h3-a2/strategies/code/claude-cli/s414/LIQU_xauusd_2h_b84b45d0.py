import pandas as pd
import numpy as np

PARAM_SPACE = {
    "thin_thresh": (0.3, 0.9, "float"),
    "ret_mult": (0.5, 2.5, "float"),
    "vol_len": (10, 120, "int"),
    "ma_len": (30, 220, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, thin_thresh, ret_mult, vol_len, ma_len, hold_bars):
    close = df["close"]
    volume = df["volume"]

    vol_ma = volume.rolling(vol_len, min_periods=vol_len).mean()
    tic_ratio = volume / vol_ma

    ret = close.pct_change()
    ret_std = ret.rolling(vol_len, min_periods=vol_len).std()

    trend_ma = close.rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["tic_ratio"] = tic_ratio
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["ret_threshold"] = -ret_mult * ret_std
    out["trend_ma"] = trend_ma
    out["above_trend"] = close > trend_ma
    return out


def generate_signals(df, thin_thresh, ret_mult, vol_len, ma_len, hold_bars):
    ind = indicators(df, thin_thresh, ret_mult, vol_len, ma_len, hold_bars)
    close = df["close"]

    thin_book = ind["tic_ratio"] < thin_thresh
    illiquid_drop = ind["ret"] < ind["ret_threshold"]
    above_trend = ind["above_trend"]

    entry_cond = thin_book & illiquid_drop & above_trend
    entry_cond = entry_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    tic_ratio_vals = ind["tic_ratio"].to_numpy()
    close_vals = close.to_numpy()
    entry_vals = entry_cond.to_numpy()

    in_position = False
    entry_idx = -1
    entry_close_prev = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            normalized = (not np.isnan(tic_ratio_vals[i])) and tic_ratio_vals[i] > 1.0
            broke_prev_close = close_vals[i] > entry_close_prev
            timed_out = bars_held >= hold_bars

            if normalized or broke_prev_close or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if (not in_position) and entry_vals[i] and i > 0:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_close_prev = close_vals[i - 1]

    return entries, exits