import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (10, 40, "int"),
    "atr_n": (20, 80, "int"),
    "exp_mult": (1.2, 2.8, "float"),
    "ma_largo": (150, 600, "int"),
    "stop_atr": (1.0, 3.5, "float"),
}


def indicators(df, m, atr_n, exp_mult, ma_largo, stop_atr):
    eps = 1e-9
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    min_low_prev = low.shift(1).rolling(m, min_periods=m).min()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    close_loc = (close - low) / (bar_range + eps)

    vol_ma = volume.rolling(atr_n, min_periods=atr_n).mean()

    ma_regime = close.rolling(ma_largo, min_periods=ma_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["min_low_prev"] = min_low_prev
    out["atr"] = atr
    out["tr"] = tr
    out["bar_range"] = bar_range
    out["close_loc"] = close_loc
    out["vol_ma"] = vol_ma
    out["ma_regime"] = ma_regime
    out["sweep_broken"] = low < min_low_prev
    return out


def generate_signals(df, m, atr_n, exp_mult, ma_largo, stop_atr):
    eps = 1e-9
    ind = indicators(df, m, atr_n, exp_mult, ma_largo, stop_atr)

    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    cond_sweep = low < ind["min_low_prev"]
    cond_close_loc = ind["close_loc"] < 0.4
    cond_expansion = ind["bar_range"] > (exp_mult * ind["atr"])
    cond_volume = volume > ind["vol_ma"]
    cond_regime = close > ind["ma_regime"]

    valid = (
        ind["min_low_prev"].notna()
        & ind["atr"].notna()
        & ind["vol_ma"].notna()
        & ind["ma_regime"].notna()
    )

    entry_signal = (
        cond_sweep
        & cond_close_loc
        & cond_expansion
        & cond_volume
        & cond_regime
        & valid
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    broken_level = np.nan

    close_vals = close.values
    atr_vals = ind["atr"].values
    min_low_vals = ind["min_low_prev"].values
    entry_sig_vals = entry_signal.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_recover = close_vals[i] > broken_level
            cond_time = bars_held >= 10
            entry_atr = atr_vals[entry_idx]
            cond_stop = (
                not np.isnan(entry_atr)
                and close_vals[i] < (entry_price - stop_atr * entry_atr)
            )

            if cond_recover or cond_time or cond_stop:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                broken_level = np.nan
                continue

        if not in_position and i > 0 and entry_sig_vals[i - 1]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            broken_level = min_low_vals[i - 1]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits