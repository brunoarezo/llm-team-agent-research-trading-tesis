import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "sd_mult": (1.0, 3.0, "float"),
    "trend_n": (50, 200, "int"),
    "drop_bars": (2, 6, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, sd_mult, trend_n, drop_bars, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n).mean()
    sd = close.rolling(ma_n).std()
    lower_band = ma - sd_mult * sd

    trend_ma = close.rolling(trend_n).mean()

    cum_return = close.pct_change(drop_bars)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["trend_ma"] = trend_ma
    out["cum_return"] = cum_return
    out["close"] = close

    return out


def generate_signals(df, ma_n, sd_mult, trend_n, drop_bars, hold_max):
    ind = indicators(df, ma_n, sd_mult, trend_n, drop_bars, hold_max)
    close = df["close"]

    cond_below_band = close < ind["lower_band"]
    cond_uptrend = close > ind["trend_ma"]
    cond_drop = ind["cum_return"] < 0

    entries = cond_below_band & cond_uptrend & cond_drop
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    ma_vals = ind["ma"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(ma_vals[i])) and (close_vals[i] >= ma_vals[i])
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i

    return entries, exits