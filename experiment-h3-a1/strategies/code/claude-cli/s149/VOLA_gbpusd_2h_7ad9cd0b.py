import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rng_n": (10, 60, "int"),
    "short_n": (2, 10, "int"),
    "comp_mult": (0.4, 1.2, "float"),
    "exp_mult": (1.2, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, rng_n, short_n, comp_mult, exp_mult, hold_max):
    rango = df["high"] - df["low"]
    rng_med = rango.rolling(rng_n, min_periods=rng_n).mean()
    rng_short = rango.rolling(short_n, min_periods=short_n).mean()

    low_n = df["low"].rolling(rng_n, min_periods=rng_n).min()
    high_n = df["high"].rolling(rng_n, min_periods=rng_n).max()
    rango_n = high_n - low_n

    close_pos = (df["close"] - low_n) / rango_n.replace(0, np.nan)
    close_ma = df["close"].rolling(short_n, min_periods=short_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rng_med"] = rng_med
    out["rng_short"] = rng_short
    out["low_n"] = low_n
    out["high_n"] = high_n
    out["rango_n"] = rango_n
    out["close_pos"] = close_pos
    out["close_ma"] = close_ma
    out["comp_threshold"] = comp_mult * rng_med
    out["exp_threshold"] = exp_mult * rng_med
    return out


def generate_signals(df, rng_n, short_n, comp_mult, exp_mult, hold_max):
    ind = indicators(df, rng_n, short_n, comp_mult, exp_mult, hold_max)

    comp_bar = ind["rango"] < ind["comp_threshold"]
    comp_sostenida = ind["rng_short"] < ind["comp_threshold"]
    close_bajo = df["close"] < (ind["low_n"] + 0.33 * ind["rango_n"])

    valid = ind["rng_med"].notna() & ind["rango_n"].notna() & ind["close_ma"].notna()

    entries_raw = comp_bar & comp_sostenida & close_bajo & valid
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    close_ma = ind["close_ma"].to_numpy()
    rango = ind["rango"].to_numpy()
    exp_thr = ind["exp_threshold"].to_numpy()
    entries_arr = entries_raw.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0

    for i in range(n):
        if not in_pos:
            if entries_arr[i]:
                entries[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_ma_cond = (not np.isnan(close_ma[i])) and close[i] > close_ma[i]
            exit_exp_cond = (not np.isnan(exp_thr[i])) and rango[i] > exp_thr[i]
            exit_hold_cond = bars_in_pos >= hold_max
            if exit_ma_cond or exit_exp_cond or exit_hold_cond:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits