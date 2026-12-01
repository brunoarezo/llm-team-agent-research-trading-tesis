import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "recovery_frac": (0.5, 0.85, "float"),
    "hold_max": (2, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, atr_n, exp_mult, recovery_frac, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = (df["high"] - df["low"])
    close_pos = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    is_expansion = tr > (exp_mult * atr)
    is_bearish_close = df["close"] < df["open"]
    is_recovered = close_pos > recovery_frac

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos
    out["is_expansion"] = is_expansion.astype(float)
    out["is_bearish_close"] = is_bearish_close.astype(float)
    out["is_recovered"] = is_recovered.astype(float)
    return out


def generate_signals(df, atr_n, exp_mult, recovery_frac, hold_max):
    ind = indicators(df, atr_n, exp_mult, recovery_frac, hold_max)

    setup = (
        (ind["is_expansion"] > 0)
        & (ind["is_bearish_close"] > 0)
        & (ind["is_recovered"] > 0)
        & ind["true_range"].notna()
        & ind["atr"].notna()
    )

    entries = setup.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = df["close"].to_numpy()
    high_entry_arr = df["high"].to_numpy()
    low_entry_arr = df["low"].to_numpy()

    in_position = False
    position_entry_pos = -1

    for i in range(n):
        if not in_position:
            if entries.iat[i]:
                in_position = True
                position_entry_pos = i
            continue

        entry_high = high_entry_arr[position_entry_pos]
        entry_low = low_entry_arr[position_entry_pos]
        bars_held = i - position_entry_pos

        hit_target = close_arr[i] > entry_high
        hit_stop = close_arr[i] < entry_low
        hit_time = bars_held >= hold_max

        if hit_target or hit_stop or hit_time:
            exits.iat[i] = True
            in_position = False
            position_entry_pos = -1

    return entries, exits