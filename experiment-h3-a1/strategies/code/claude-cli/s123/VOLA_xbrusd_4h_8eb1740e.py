import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "drop_mult": (0.5, 3.0, "float"),
    "contract_mult": (0.3, 1.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, drop_mult, contract_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    ret_close = close.pct_change()
    ret_prev = ret_close.shift(1)
    atr_prev = atr.shift(1)
    drop_threshold = -drop_mult * (atr_prev / prev_close.shift(1))

    rng = high - low
    rng_prev = rng.shift(1)
    low_prev = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_prev"] = ret_prev
    out["drop_threshold"] = drop_threshold
    out["rng_ratio"] = rng / rng_prev
    out["contract_mult_level"] = contract_mult
    out["close_vs_low_prev"] = close - low_prev
    return out


def generate_signals(df, atr_n, drop_mult, contract_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    ret_close = close.pct_change()
    ret_prev = ret_close.shift(1)
    atr_prev = atr.shift(1)
    prev_close_prev = prev_close.shift(1)
    drop_threshold = -drop_mult * (atr_prev / prev_close_prev)

    drop_condition = ret_prev < drop_threshold

    rng = high - low
    rng_prev = rng.shift(1)
    contraction_condition = rng < contract_mult * rng_prev

    low_prev = low.shift(1)
    close_above_low_condition = close > low_prev

    entries = drop_condition & contraction_condition & close_above_low_condition
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close_two_back = close.shift(2)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    target_level = close_two_back.to_numpy()

    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        recovered = False
        for j in range(i + 1, exit_i + 1):
            level = target_level[j] if j < len(target_level) else np.nan
            if not np.isnan(level) and close_vals[j] > level:
                exit_i = j
                recovered = True
                break
        exits.iloc[exit_i] = True

    return entries, exits