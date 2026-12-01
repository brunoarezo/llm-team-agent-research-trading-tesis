import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "band_usd": (0.3, 4.0, "float"),
    "act_n": (10, 100, "int"),
    "act_mult": (1.2, 4.0, "float"),
    "hold_max": (6, 90, "int"),
}


def indicators(df_a, df_b, ma_n, band_usd, act_n, act_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = close_a - close_b
    spread_ma = spread.rolling(ma_n, min_periods=ma_n).mean()

    upper = spread_ma + band_usd
    lower = spread_ma - band_usd

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    med_a = vol_a.rolling(act_n, min_periods=act_n).median()
    med_b = vol_b.rolling(act_n, min_periods=act_n).median()

    ratio_a = vol_a / med_a
    ratio_b = vol_b / med_b

    activity_spike = (ratio_a >= act_mult) | (ratio_b >= act_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_ma"] = spread_ma
    out["upper_band"] = upper
    out["lower_band"] = lower
    out["vol_ratio_a"] = ratio_a
    out["vol_ratio_b"] = ratio_b
    out["activity_spike"] = activity_spike

    return out


def generate_signals(df_a, df_b, ma_n, band_usd, act_n, act_mult, hold_max):
    ind = indicators(df_a, df_b, ma_n, band_usd, act_n, act_mult, hold_max)

    spread = ind["spread"]
    spread_ma = ind["spread_ma"]
    upper = ind["upper_band"]
    lower = ind["lower_band"]
    activity_spike = ind["activity_spike"]

    valid = spread_ma.notna()

    cheap = valid & activity_spike & (spread < lower)
    expensive = valid & activity_spike & (spread > upper)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    spread_vals = spread.values
    spread_ma_vals = spread_ma.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        s = spread_vals[i]
        m = spread_ma_vals[i]

        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if s >= m or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if s <= m or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short