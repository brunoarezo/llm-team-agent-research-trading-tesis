import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (1, 3, "int"),
    "ret_n": (3, 20, "int"),
    "hold_bars": (4, 40, "int"),
    "tp_k": (0.5, 4.0, "float"),
    "atr_period": (10, 30, "int"),
}


def indicators(df, dow_entry, ret_n, hold_bars, tp_k, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_prev = close.pct_change(int(ret_n))

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_period), min_periods=int(atr_period)).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_entry_dow = (dow == int(dow_entry))

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["atr"] = atr
    out["is_entry_dow"] = is_entry_dow.astype(int)
    return out


def generate_signals(df, dow_entry, ret_n, hold_bars, tp_k, atr_period):
    ind = indicators(df, dow_entry, ret_n, hold_bars, tp_k, atr_period)
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_entry_dow = (dow == int(dow_entry))
    prev_dow = dow.shift(1)
    is_first_bar_of_dow = is_entry_dow & (prev_dow != int(dow_entry))

    ret_prev = ind["ret_prev"]
    weak_prior = ret_prev < 0

    entries = (is_first_bar_of_dow & weak_prior).fillna(False)

    n = len(df)
    entry_idx = np.where(entries.to_numpy())[0]

    exits = pd.Series(False, index=df.index)
    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    hold = int(hold_bars)
    k = float(tp_k)

    for i in entry_idx:
        entry_close = close_vals[i]
        atr_at_entry = atr_vals[i]
        if np.isnan(atr_at_entry):
            tp_level = np.inf
        else:
            tp_level = entry_close + k * atr_at_entry

        time_exit_idx = i + hold
        limit = min(time_exit_idx, n - 1)

        exit_pos = None
        for j in range(i + 1, limit + 1):
            if close_vals[j] > tp_level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit

        exits.iloc[exit_pos] = True

    return entries, exits