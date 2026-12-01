import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "trend_n": (30, 120, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_n, k_banda, trend_n, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n).mean()
    ret = close.pct_change()
    std = ret.rolling(ma_n).std()
    lower_band = ma - k_banda * std * close

    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_std"] = std
    out["lower_band"] = lower_band
    out["trend_ma"] = trend_ma
    out["dist_to_lower"] = close - lower_band
    out["dist_to_trend"] = close - trend_ma
    return out


def generate_signals(df, ma_n, k_banda, trend_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, k_banda, trend_n, hold_max)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    trend_ma = ind["trend_ma"]

    valid = ma.notna() & lower_band.notna() & trend_ma.notna()

    raw_entry = (close < lower_band) & (close > trend_ma) & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    n = len(df)
    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cross_up = close_vals[i] > ma_vals[i] if not np.isnan(ma_vals[i]) else False
            timed_out = bars_in_trade >= hold_max
            if cross_up or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits