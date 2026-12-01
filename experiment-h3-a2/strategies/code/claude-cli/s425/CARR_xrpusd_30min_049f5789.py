import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (24, 400, "int"),
    "min_drift": (0.3, 2.0, "float"),
    "hold_bars": (6, 60, "int"),
    "take_pct": (0.01, 0.05, "float"),
    "ma_slope_lb": (4, 30, "int"),
}


def indicators(df, ma_len, min_drift, hold_bars, take_pct, ma_slope_lb):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    ma_prev = ma.shift(ma_slope_lb)
    ma_slope_up = ma > ma_prev

    ret = close.pct_change()
    ret_std = ret.rolling(100, min_periods=100).std()

    regime_up = (close > ma) & ma_slope_up

    dip = (close < close.shift(1)) & (ret < -min_drift * ret_std)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["ma_slope_up"] = ma_slope_up.astype(float)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["regime_up"] = regime_up.astype(float)
    out["dip"] = dip.astype(float)
    return out


def generate_signals(df, ma_len, min_drift, hold_bars, take_pct, ma_slope_lb):
    ind = indicators(df, ma_len, min_drift, hold_bars, take_pct, ma_slope_lb)
    close = df["close"]

    regime_up = ind["regime_up"] > 0
    dip = ind["dip"] > 0
    above_ma = close > ind["ma"]

    valid = ind["ma"].notna() & ind["ma_prev"].notna() & ind["ret_std"].notna()

    entry_signal = regime_up & dip & above_ma & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close_vals = close.values
    ma_vals = ind["ma"].values
    entry_signal_vals = entry_signal.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False
            if bars_held >= hold_bars:
                exit_now = True
            elif not np.isnan(ma_vals[i]) and close_vals[i] < ma_vals[i]:
                exit_now = True
            elif close_vals[i] >= entry_price * (1 + take_pct):
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
        else:
            if i > 0 and entry_signal_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]

    return entries, exits