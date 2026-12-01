import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (50, 250, "int"),
    "slope_n": (5, 40, "int"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.1, 2.5, "float"),
}


def indicators(df, ma_long, slope_n, vol_n, vol_mult):
    close = df["close"]

    ma = close.rolling(ma_long).mean()
    ma_slope = ma - ma.shift(slope_n)

    returns = close.pct_change()
    vol = returns.rolling(vol_n).std()
    vol_median_500 = vol.rolling(500, min_periods=vol_n).median()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_slope"] = ma_slope
    out["vol"] = vol
    out["vol_median_500"] = vol_median_500
    out["vol_ratio"] = vol / vol_median_500
    return out


def generate_signals(df, ma_long, slope_n, vol_n, vol_mult):
    ind = indicators(df, ma_long, slope_n, vol_n, vol_mult)
    close = df["close"]

    above_ma = close > ind["ma"]
    slope_up = ind["ma_slope"] > 0
    vol_contracted = ind["vol"] < ind["vol_median_500"]

    entries = above_ma & slope_up & vol_contracted
    entries = entries.fillna(False)

    below_ma = close < ind["ma"]
    vol_stress = ind["vol"] > (vol_mult * ind["vol_median_500"])

    exits = below_ma | vol_stress
    exits = exits.fillna(False)

    return entries, exits