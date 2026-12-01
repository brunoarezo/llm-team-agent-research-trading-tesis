import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "exp_min": (1.1, 2.5, "float"),
    "hold_bars": (3, 20, "int"),
    "obj_atr": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, exp_min, hold_bars, obj_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rng = high - low
    rng_prev = rng.shift(1)

    comb_high = pd.concat([high, high.shift(1)], axis=1).max(axis=1)
    comb_low = pd.concat([low, low.shift(1)], axis=1).min(axis=1)
    comb_range = comb_high - comb_low

    close_pos = (close - comb_low) / comb_range.replace(0, np.nan)

    close_lag2 = close.shift(2)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rng"] = rng
    out["rng_prev"] = rng_prev
    out["comb_high"] = comb_high
    out["comb_low"] = comb_low
    out["comb_range"] = comb_range
    out["close_pos"] = close_pos
    out["close_lag2"] = close_lag2
    out["exp_threshold"] = exp_min * atr
    out["target_price"] = close + obj_atr * atr
    out["stop_price"] = comb_low
    return out


def generate_signals(df, atr_n, exp_min, hold_bars, obj_atr):
    ind = indicators(df, atr_n, exp_min, hold_bars, obj_atr)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    valid = ind["atr"].notna() & ind["rng_prev"].notna() & ind["close_lag2"].notna() & ind["comb_range"].notna() & (ind["comb_range"] > 0)

    cond_expansion = (ind["rng"] > ind["exp_threshold"]) & (ind["rng_prev"] > ind["exp_threshold"])
    cond_inner_close = (ind["close_pos"] >= 0.30) & (ind["close_pos"] <= 0.70)
    cond_lower_than_2 = close < ind["close_lag2"]

    entries = valid & cond_expansion & cond_inner_close & cond_lower_than_2
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    target_arr = ind["target_price"].to_numpy()
    stop_arr = ind["stop_price"].to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()

    for i in entry_idx:
        target = target_arr[i]
        stop = stop_arr[i]
        if np.isnan(target) or np.isnan(stop):
            continue
        last = min(i + hold_bars, n - 1)
        exit_pos = last
        for j in range(i + 1, last + 1):
            if high_arr[j] >= target or low_arr[j] < stop:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits