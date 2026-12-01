import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (30, 150, "int"),
    "conf_n": (2, 20, "int"),
    "hold_max": (60, 400, "int"),
}


def indicators(df, sma_n, conf_n, hold_max):
    close = df["close"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    close_lag_conf = close.shift(conf_n)

    above_sma = close > sma
    above_lag = close > close_lag_conf

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_lag_conf"] = close_lag_conf
    out["above_sma"] = above_sma.astype(float)
    out["above_lag"] = above_lag.astype(float)

    return out


def generate_signals(df, sma_n, conf_n, hold_max):
    close = df["close"]
    n = len(df)

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()
    close_lag_conf = close.shift(conf_n)

    above_sma = close > sma
    above_lag = close > close_lag_conf

    raw_entry_cond = above_sma & above_lag

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    sma_vals = sma.values
    cond_vals = raw_entry_cond.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            exit_by_state = not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            exit_by_time = bars_in_pos >= hold_max
            if exit_by_state or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits