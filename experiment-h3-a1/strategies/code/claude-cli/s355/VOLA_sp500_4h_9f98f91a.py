import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (5, 30, "int"),
    "look_len": (10, 60, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "ma_len": (20, 150, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, vol_len, look_len, vol_mult, ma_len, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(vol_len).std()
    vol_avg_500 = realized_vol.rolling(500, min_periods=50).mean()

    vol_peak_max = realized_vol.rolling(look_len).max()
    vol_ratio_peak = vol_peak_max / vol_avg_500

    vol_ratio_now = realized_vol / vol_avg_500
    vol_look_ago = realized_vol.shift(look_len)

    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_avg_500"] = vol_avg_500
    out["vol_peak_max"] = vol_peak_max
    out["vol_ratio_peak"] = vol_ratio_peak
    out["vol_ratio_now"] = vol_ratio_now
    out["vol_look_ago"] = vol_look_ago
    out["ma"] = ma
    out["close_above_ma"] = close - ma
    return out


def generate_signals(df, vol_len, look_len, vol_mult, ma_len, hold_max):
    close = df["close"]
    ind = indicators(df, vol_len, look_len, vol_mult, ma_len, hold_max)

    realized_vol = ind["realized_vol"]
    vol_avg_500 = ind["vol_avg_500"]
    vol_ratio_peak = ind["vol_ratio_peak"]
    vol_look_ago = ind["vol_look_ago"]
    ma = ind["ma"]

    had_vol_spike = vol_ratio_peak > vol_mult
    normalizing = (realized_vol < vol_look_ago) & (realized_vol < vol_mult * vol_avg_500)
    trend_intact = close > ma

    valid = realized_vol.notna() & vol_avg_500.notna() & vol_look_ago.notna() & ma.notna()

    entry_cond = had_vol_spike & normalizing & trend_intact & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    vol_below_avg = realized_vol < vol_avg_500
    close_below_ma = close < ma

    in_position = False
    entry_idx = -1

    entry_cond_arr = entry_cond.values
    vol_below_avg_arr = vol_below_avg.values
    close_below_ma_arr = close_below_ma.values
    valid_arr = valid.values

    for i in range(n):
        if not in_position:
            if i > 0 and entry_cond_arr[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cond_a = valid_arr[i] and vol_below_avg_arr[i]
            cond_b = close_below_ma_arr[i]
            cond_c = bars_held >= hold_max
            if cond_a or cond_b or cond_c:
                exits.iloc[i] = True
                in_position = False

    return entries, exits