import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 40, "int"),
    "pct": (20.0, 50.0, "float"),
    "chan_len": (10, 50, "int"),
    "ma_len": (10, 60, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, vol_len, pct, chan_len, ma_len, hold_max):
    close = df["close"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    rolling_std = log_ret.rolling(vol_len).std()

    # Percentil móvil de la propia distribución de las últimas 500 barras
    vol_pct_low = rolling_std.rolling(500, min_periods=vol_len).quantile(pct / 100.0)
    vol_pct_high = rolling_std.rolling(500, min_periods=vol_len).quantile(0.70)

    chan_low = low.shift(1).rolling(chan_len).min()

    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_std"] = rolling_std
    out["vol_pct_low"] = vol_pct_low
    out["vol_pct_high"] = vol_pct_high
    out["chan_low"] = chan_low
    out["ma"] = ma
    return out


def generate_signals(df, vol_len, pct, chan_len, ma_len, hold_max):
    ind = indicators(df, vol_len, pct, chan_len, ma_len, hold_max)

    close = df["close"]
    low = df["low"]

    vol_compressed = ind["rolling_std"] < ind["vol_pct_low"]
    channel_intact = low > ind["chan_low"]
    above_ma = close > ind["ma"]

    entries = (vol_compressed & channel_intact & above_ma).fillna(False)

    vol_expanded = ind["rolling_std"] > ind["vol_pct_high"]
    channel_broken = close < ind["chan_low"]

    exit_signal = (vol_expanded | channel_broken).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits