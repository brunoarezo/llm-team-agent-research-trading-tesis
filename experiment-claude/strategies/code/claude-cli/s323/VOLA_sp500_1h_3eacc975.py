import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "n_drop": (2, 6, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "r_exp": (1.0, 2.5, "float"),
    "hold_max": (4, 24, "int"),
}


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, n_drop, k_sigma, r_exp, hold_max):
    close = df["close"].copy()
    high = df["high"]
    low = df["low"]

    atr = _atr(df, n_atr)

    cum_ret = close.pct_change(n_drop)

    bar_range = (high - low)
    avg_range_prev = bar_range.shift(1).rolling(n_atr, min_periods=n_atr).mean()
    range_expansion = bar_range / avg_range_prev

    rng = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / rng

    sma_close = close.rolling(n_atr, min_periods=n_atr).mean()

    drop_threshold = -k_sigma * (atr / close)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_ret"] = cum_ret
    out["drop_threshold"] = drop_threshold
    out["range_expansion"] = range_expansion
    out["close_position"] = close_position
    out["sma_close"] = sma_close
    return out


def generate_signals(df, n_atr, n_drop, k_sigma, r_exp, hold_max):
    ind = indicators(df, n_atr, n_drop, k_sigma, r_exp, hold_max)

    close = df["close"]

    cond_drop = ind["cum_ret"] < ind["drop_threshold"]
    cond_expansion = ind["range_expansion"] > r_exp
    cond_lower_third = ind["close_position"] < (1.0 / 3.0)

    raw_entry = (cond_drop & cond_expansion & cond_lower_third).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sma_close = ind["sma_close"]
    atr = ind["atr"]

    in_position = False
    entry_idx = None
    entry_price = None

    raw_entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()
    sma_vals = sma_close.to_numpy()
    atr_vals = atr.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            time_stop = bars_held >= hold_max
            cum_from_entry = (close_vals[i] / entry_price) - 1.0
            hard_stop = (not np.isnan(atr_vals[i])) and (
                cum_from_entry < -2.0 * (atr_vals[i] / entry_price)
            )

            if recovered or time_stop or hard_stop:
                exits_vals[i] = True
                in_position = False
                entry_idx = None
                entry_price = None

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits