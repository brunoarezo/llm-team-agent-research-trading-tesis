import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (4, 16, "int"),
    "n_base": (48, 192, "int"),
    "n_break": (8, 32, "int"),
    "exp_mult": (1.1, 2.5, "float"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_fast, n_base, n_break, exp_mult, stop_atr):
    atr_fast = _atr(df, n_fast)
    atr_base = _atr(df, n_base)
    vol_ratio = atr_fast / atr_base
    prior_high = df["high"].shift(1).rolling(n_break, min_periods=n_break).max()

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_fast
    out["atr_base"] = atr_base
    out["vol_ratio"] = vol_ratio
    out["prior_high"] = prior_high
    out["exp_mult"] = exp_mult
    out["stop_atr"] = stop_atr
    return out


def generate_signals(df, n_fast, n_base, n_break, exp_mult, stop_atr):
    ind = indicators(df, n_fast, n_base, n_break, exp_mult, stop_atr)

    vol_ratio = ind["vol_ratio"]
    prior_high = ind["prior_high"]
    atr_fast = ind["atr_fast"]

    entries = (vol_ratio > exp_mult) & (df["close"] > prior_high)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_close = np.nan
    bars_held = 0

    close = df["close"].values
    atr_fast_vals = atr_fast.values
    vol_ratio_vals = vol_ratio.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)
    hold_max = 24

    for i in range(n):
        if in_pos:
            bars_held += 1
            stop_level = entry_close - stop_atr * atr_fast_vals[i]
            vr = vol_ratio_vals[i]
            exhausted = (not np.isnan(vr)) and (vr < 1.0)
            stopped = (not np.isnan(stop_level)) and (close[i] < stop_level)
            timed_out = bars_held >= hold_max

            if stopped or exhausted or timed_out:
                exits_vals[i] = True
                in_pos = False
                entry_close = np.nan
                bars_held = 0
                if entries_vals[i]:
                    in_pos = True
                    entry_close = close[i]
                    bars_held = 0
        else:
            if entries_vals[i]:
                in_pos = True
                entry_close = close[i]
                bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits