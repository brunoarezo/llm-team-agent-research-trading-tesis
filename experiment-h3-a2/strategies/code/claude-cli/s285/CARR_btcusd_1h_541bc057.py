import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 80, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.0, 1.5, "float"),
    "mult": (1.0, 3.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, n, z_in, z_out, mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_close = close.rolling(n, min_periods=n).mean()
    std_close = close.rolling(n, min_periods=n).std()
    z = (close - sma_close) / std_close.replace(0.0, np.nan)

    sma_vol = volume.rolling(n, min_periods=n).mean()
    vol_ratio = volume / sma_vol.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_close"] = sma_close
    out["std_close"] = std_close
    out["z"] = z
    out["sma_vol"] = sma_vol
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n, z_in, z_out, mult, hold_max):
    ind = indicators(df, n, z_in, z_out, mult, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    raw_entries = (z < -z_in) & (vol_ratio > mult)
    raw_entries = raw_entries.fillna(False).to_numpy(copy=True)

    z_vals = z.to_numpy(copy=True)
    z_valid = ~np.isnan(z_vals)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n_bars):
        if in_position:
            bars_in_pos += 1
            recovered = z_valid[i] and (z_vals[i] >= -z_out)
            timed_out = bars_in_pos >= hold_max
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entries[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits