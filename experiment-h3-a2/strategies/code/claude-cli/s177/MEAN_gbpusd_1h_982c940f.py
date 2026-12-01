import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rank_n": (10, 60, "int"),
    "spike_n": (3, 20, "int"),
    "mult_low": (0.2, 1.2, "float"),
    "mult_high": (1.2, 6.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, rank_n, spike_n, mult_low, mult_high, hold_max):
    close = df["close"]
    volume = df["volume"]

    close_pctl10 = close.rolling(rank_n, min_periods=rank_n).quantile(0.10)
    close_ma = close.rolling(rank_n, min_periods=rank_n).mean()
    vol_mean = volume.rolling(rank_n, min_periods=rank_n).mean()
    vol_max_recent = volume.shift(1).rolling(spike_n, min_periods=spike_n).max()

    out = pd.DataFrame(
        {
            "close_pctl10": close_pctl10,
            "close_ma": close_ma,
            "vol_mean": vol_mean,
            "vol_max_recent": vol_max_recent,
            "vol_current": volume,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rank_n, spike_n, mult_low, mult_high, hold_max):
    ind = indicators(df, rank_n, spike_n, mult_low, mult_high, hold_max)
    close = df["close"]

    cond_price = close < ind["close_pctl10"]
    cond_low_vol = ind["vol_current"] < (mult_low * ind["vol_mean"])
    cond_spike = ind["vol_max_recent"] > (mult_high * ind["vol_mean"])

    entry_raw = (cond_price & cond_low_vol & cond_spike).fillna(False).to_numpy()
    exit_ma = (close >= ind["close_ma"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_ma[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s