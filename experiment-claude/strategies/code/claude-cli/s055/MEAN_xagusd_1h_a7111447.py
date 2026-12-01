import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 12, "int"),
    "n": (20, 80, "int"),
    "m": (1.0, 3.5, "float"),
    "v": (1.2, 3.5, "float"),
    "h": (4, 24, "int"),
}


def indicators(df, k, n, m, v, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret1 = close.pct_change()
    ret_k = close.pct_change(k)
    std_k = ret1.rolling(n).std() * np.sqrt(k)

    vol_ma = volume.rolling(n).mean()
    vol_ratio = volume / vol_ma

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    exit_ma = close.rolling(max(int(n / 4), 2)).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["std_k"] = std_k
    out["z_threshold"] = -m * std_k
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, k, n, m, v, h):
    ind = indicators(df, k, n, m, v, h)

    extension = ind["ret_k"] < ind["z_threshold"]
    volume_spike = ind["vol_ratio"] > v
    absorption = ind["close_pos"] > (2.0 / 3.0)

    entries = extension & volume_spike & absorption
    entries = entries.fillna(False)

    close = df["close"]
    exit_ma = ind["exit_ma"]

    recovered = close >= exit_ma
    recovered = recovered.fillna(False)

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_pos = 0
    entry_idx = -1

    entries_arr = entries.to_numpy()
    recovered_arr = recovered.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_pos += 1
            if recovered_arr[i] or bars_in_pos >= h:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits