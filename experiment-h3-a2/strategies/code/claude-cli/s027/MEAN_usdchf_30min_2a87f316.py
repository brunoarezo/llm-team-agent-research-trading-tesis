import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 15, "int"),
    "n": (100, 800, "int"),
    "z_in": (1.2, 3.5, "float"),
    "n_ma": (10, 40, "int"),
    "atr_mult": (0.8, 3.0, "float"),
}


def indicators(df, k, n, z_in, n_ma, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_k = close / close.shift(k) - 1.0
    std_ret_k = ret_k.rolling(n).std()
    zscore = ret_k / std_ret_k

    ma_n_ma = close.rolling(n_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    rng = high - low
    absorption_ratio = (close - low) / rng
    absorption_ratio = absorption_ratio.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["zscore"] = zscore
    out["ma_n_ma"] = ma_n_ma
    out["atr14"] = atr14
    out["absorption_ratio"] = absorption_ratio
    return out


def generate_signals(df, k, n, z_in, n_ma, atr_mult):
    ind = indicators(df, k, n, z_in, n_ma, atr_mult)
    close = df["close"]

    absorption_min = 0.25
    max_hold = 12  # h: barras en posición (30min c/u -> 6h)

    raw_entry = (ind["zscore"] < -z_in) & (ind["absorption_ratio"] > absorption_min)

    close_vals = close.values
    ma_vals = ind["ma_n_ma"].values
    atr_vals = ind["atr14"].values
    raw_entry_vals = raw_entry.values

    n_bars = len(df)
    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n_bars):
        price = close_vals[i]
        if not in_position:
            if raw_entry_vals[i] and not np.isnan(ma_vals[i]) and not np.isnan(atr_vals[i]):
                in_position = True
                entry_price = price
                entry_atr = atr_vals[i]
                bars_held = 0
                entries_arr[i] = True
        else:
            bars_held += 1
            stop_price = entry_price - atr_mult * entry_atr
            hit_stop = price <= stop_price
            hit_ma = (not np.isnan(ma_vals[i])) and (price >= ma_vals[i])
            hit_time = bars_held >= max_hold
            if hit_stop or hit_ma or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits