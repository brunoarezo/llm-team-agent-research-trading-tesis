import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_k": (0.5, 3.0, "float"),
    "recover_frac": (0.4, 0.9, "float"),
    "atr_window": (5, 40, "int"),
    "hold_max": (2, 20, "int"),
    "bars_per_session": (10, 30, "int"),
}


def _session_bar_index(df, bars_per_session):
    n = len(df)
    idx = np.arange(n) % int(bars_per_session)
    return pd.Series(idx, index=df.index)


def indicators(df, drop_k, recover_frac, atr_window, hold_max, bars_per_session):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    atr = rng.rolling(window=int(atr_window), min_periods=int(atr_window)).mean()

    close_prev = close.shift(1)
    ret = (close - close_prev) / close_prev

    atr_pct = atr / close

    drop_threshold = -drop_k * atr_pct

    recover_pos = (close - low) / rng.replace(0, np.nan)

    bar_pos_in_session = _session_bar_index(df, bars_per_session)

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["atr"] = atr
    out["ret"] = ret
    out["atr_pct"] = atr_pct
    out["drop_threshold"] = drop_threshold
    out["recover_pos"] = recover_pos
    out["bar_pos_in_session"] = bar_pos_in_session
    return out


def generate_signals(df, drop_k, recover_frac, atr_window, hold_max, bars_per_session):
    ind = indicators(df, drop_k, recover_frac, atr_window, hold_max, bars_per_session)

    high = df["high"]

    cond_drop = ind["ret"] <= ind["drop_threshold"]
    cond_recover = ind["recover_pos"] >= recover_frac
    cond_not_first_bar = ind["bar_pos_in_session"] > 0

    valid = ind["ret"].notna() & ind["atr"].notna() & ind["recover_pos"].notna()

    entries_raw = cond_drop & cond_recover & cond_not_first_bar & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    bars_per_session_int = int(bars_per_session)
    hold_max_int = int(hold_max)

    in_position = False
    entry_pos = None
    entry_high = None

    entries_raw_arr = entries_raw.values
    high_arr = high.values
    bar_pos_arr = ind["bar_pos_in_session"].values

    for i in range(n):
        if not in_position:
            if entries_raw_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                entry_high = high_arr[i]
        else:
            is_last_of_session = (
                i == n - 1 or bar_pos_arr[i + 1] == 0
            )
            hit_target = high_arr[i] > entry_high and close_gt_high(df, i, entry_high)
            bars_held = i - entry_pos

            exit_now = False
            if close_gt_high(df, i, entry_high):
                exit_now = True
            elif bars_held >= hold_max_int:
                exit_now = True
            elif is_last_of_session:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_pos = None
                entry_high = None

    return entries, exits


def close_gt_high(df, i, level):
    return df["close"].values[i] > level