import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "z_ent": (0.5, 3.0, "float"),
    "z_stop": (2.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, atr_n, z_ent, z_stop, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_safe = atr.replace(0.0, np.nan)

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    z = (sma - close) / atr_safe

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "sma": sma,
            "z": z,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, z_ent, z_stop, hold_max):
    ind = indicators(df, ma_n, atr_n, z_ent, z_stop, hold_max)
    close = df["close"]
    sma = ind["sma"]
    z = ind["z"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()
    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        if not in_position:
            if not np.isnan(zi) and zi > z_ent:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            back_to_mean = close_vals[i] >= sma_vals[i] if not np.isnan(sma_vals[i]) else False
            blown_through = (not np.isnan(zi)) and (zi > z_stop)
            timed_out = bars_held >= hold_max

            if back_to_mean or blown_through or timed_out:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits