import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_n": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, lookback_n, vol_n, k_entrada, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    R = np.log(close / close.shift(lookback_n))

    S = log_ret.rolling(vol_n).std()

    denom = S * np.sqrt(lookback_n)
    z = R / denom.replace(0.0, np.nan)

    rolling_min = close.shift(1).rolling(lookback_n).min()

    sma = close.rolling(lookback_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["R"] = R
    out["S"] = S
    out["z"] = z
    out["rolling_min"] = rolling_min
    out["sma"] = sma

    return out


def generate_signals(df, lookback_n, vol_n, k_entrada, hold_max):
    close = df["close"]

    ind = indicators(df, lookback_n, vol_n, k_entrada, hold_max)
    z = ind["z"]
    rolling_min = ind["rolling_min"]
    sma = ind["sma"]

    raw_entries = (z < -k_entrada) & (close > rolling_min)
    raw_entries = raw_entries.fillna(False).to_numpy(copy=True)

    close_vals = close.to_numpy(copy=True)
    sma_vals = sma.to_numpy(copy=True)
    sma_valid = sma.notna().to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entries[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_by_sma = sma_valid[i] and (close_vals[i] > sma_vals[i])
            exit_by_time = bars_in_position >= hold_max
            if exit_by_sma or exit_by_time:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits