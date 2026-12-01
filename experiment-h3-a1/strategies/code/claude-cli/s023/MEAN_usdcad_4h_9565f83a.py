import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "frac_banda": (0.0, 0.5, "float"),
    "frac_vol": (0.2, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_rango, frac_banda, frac_vol, hold_max):
    low_min = df["low"].rolling(n_rango).min()
    high_max = df["high"].rolling(n_rango).max()
    rango = high_max - low_min
    banda_inf = low_min + frac_banda * rango
    ma_n = df["close"].rolling(n_rango).mean()
    vol_mean20 = df["volume"].rolling(20).mean()
    vol_ratio = df["volume"] / vol_mean20

    out = pd.DataFrame(
        {
            "low_min": low_min,
            "high_max": high_max,
            "rango": rango,
            "banda_inf": banda_inf,
            "ma_n": ma_n,
            "vol_mean20": vol_mean20,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, frac_banda, frac_vol, hold_max):
    ind = indicators(df, n_rango, frac_banda, frac_vol, hold_max)
    close = df["close"]

    cond_entry_raw = (
        (close < ind["banda_inf"])
        & (ind["vol_ratio"] < frac_vol)
        & ind["banda_inf"].notna()
        & ind["vol_ratio"].notna()
    )
    cond_exit_ma = close > ind["ma_n"]

    entry_arr = cond_entry_raw.to_numpy()
    exit_ma_arr = cond_exit_ma.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_ma_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s