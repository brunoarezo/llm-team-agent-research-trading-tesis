import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_exp": (1.1, 2.5, "float"),
    "n_atr": (8, 40, "int"),
    "n_salida": (3, 20, "int"),
    "hold_max": (5, 40, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def indicators(df, k_exp, n_atr, n_salida, hold_max, k_stop):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_ref = tr.rolling(window=int(n_atr), min_periods=int(n_atr)).mean().shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    bearish = close < open_
    two_bearish = bearish & bearish.shift(1)

    range_expansion = tr / atr_ref

    prior_high_n = high.shift(1).rolling(window=int(n_salida), min_periods=int(n_salida)).max()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_ref"] = atr_ref
    out["range_expansion"] = range_expansion
    out["close_pos_in_range"] = close_pos
    out["two_bearish_closes"] = two_bearish.astype(float)
    out["prior_high_n"] = prior_high_n

    return out


def generate_signals(df, k_exp, n_atr, n_salida, hold_max, k_stop):
    ind = indicators(df, k_exp, n_atr, n_salida, hold_max, k_stop)

    entries_raw = (
        (ind["two_bearish_closes"] > 0)
        & (ind["range_expansion"] > k_exp)
        & (ind["close_pos_in_range"] < (1.0 / 3.0))
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    atr_ref = ind["atr_ref"].values
    prior_high_n = ind["prior_high_n"].values
    entries_raw_vals = entries_raw.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_level = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                atr_val = atr_ref[i]
                target = prior_high_n[i]
                if np.isnan(atr_val) or np.isnan(target):
                    continue
                in_position = True
                entry_idx = i
                entry_price = close[i]
                target_level = target
                stop_level = entry_price - k_stop * atr_val
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            hit_target = close[i] > target_level
            hit_stop = close[i] < stop_level
            hit_max_hold = bars_held >= int(hold_max)

            if hit_target or hit_stop or hit_max_hold:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_level = np.nan
                stop_level = np.nan

    return entries, exits