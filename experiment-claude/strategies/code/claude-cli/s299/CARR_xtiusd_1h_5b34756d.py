import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (100, 400, "int"),
    "vol_n": (10, 40, "int"),
    "pull_n": (5, 30, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, ma_larga, vol_n, pull_n, hold_max):
    close = df["close"].astype(float)

    ma_larga_s = close.rolling(window=ma_larga, min_periods=ma_larga).mean()

    log_ret = np.log(close / close.shift(1))
    vol_real = log_ret.rolling(window=vol_n, min_periods=vol_n).std()
    vol_mediana = vol_real.rolling(window=250, min_periods=250).median()

    prev_close = close.shift(1)
    min_prev = prev_close.rolling(window=pull_n, min_periods=pull_n).min()
    max_prev = prev_close.rolling(window=pull_n, min_periods=pull_n).max()

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga_s
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["min_prev"] = min_prev
    out["max_prev"] = max_prev
    out["sesgo_rollo"] = (close > ma_larga_s).astype(int)
    out["vol_contraida"] = (vol_real < vol_mediana).astype(int)
    out["retroceso"] = (close < min_prev).astype(int)

    return out


def generate_signals(df, ma_larga, vol_n, pull_n, hold_max):
    close = df["close"].astype(float)
    ind = indicators(df, ma_larga, vol_n, pull_n, hold_max)

    cond_rollo = close > ind["ma_larga"]
    cond_vol = ind["vol_real"] < ind["vol_mediana"]
    cond_retroceso = close < ind["min_prev"]

    entries_raw = (cond_rollo & cond_vol & cond_retroceso).fillna(False)
    entries = entries_raw.to_numpy(dtype=bool, copy=True)

    exit_signal_raw = (close > ind["max_prev"]).fillna(False)
    exit_signal = exit_signal_raw.to_numpy(dtype=bool, copy=True)

    n = len(close)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_signal[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entries[i] = False
                continue

        if not in_position and entries[i]:
            in_position = True
            bars_in_pos = 0

    entries_out = pd.Series(entries, index=df.index)
    exits_out = pd.Series(exits, index=df.index)

    return entries_out, exits_out