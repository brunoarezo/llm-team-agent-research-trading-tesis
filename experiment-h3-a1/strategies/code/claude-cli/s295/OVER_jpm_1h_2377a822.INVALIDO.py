import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "hold_max": (2, 10, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_rango, hold_max):
    sess = _session_id(df.index)

    open_first = df["open"].groupby(sess).transform("first")
    close_last = df["close"].groupby(sess).transform("last")
    is_last_bar = sess != sess.shift(-1)
    is_last_bar = is_last_bar.fillna(False)
    is_last_bar.iloc[-1] = True

    session_return = close_last - open_first
    bar_range = df["high"] - df["low"]

    last_bar_range = bar_range.where(is_last_bar)
    last_bar_range_ffill = last_bar_range.ffill()
    avg_last_range = last_bar_range_ffill.shift(1).rolling(
        window=n_rango, min_periods=n_rango
    ).mean()

    out = pd.DataFrame(index=df.index)
    out["session_return"] = session_return
    out["bar_range"] = bar_range
    out["is_last_bar"] = is_last_bar.astype(bool)
    out["avg_last_range"] = avg_last_range
    return out


def generate_signals(df, n_rango, hold_max):
    ind = indicators(df, n_rango, hold_max)

    sess = _session_id(df.index)
    is_first_bar = sess != sess.shift(1)
    is_first_bar = is_first_bar.fillna(True)

    entry_cond = (
        ind["is_last_bar"]
        & (ind["session_return"] < 0)
        & (ind["bar_range"] < ind["avg_last_range"])
    )
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_bar_arr = is_first_bar.to_numpy()
    entry_cond_arr = entry_cond.to_numpy()

    in_position = False
    bars_held = 0
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_by_next_open = (i > entry_idx) and is_first_bar_arr[i]
            exit_by_timeout = bars_held >= hold_max
            if exit_by_next_open or exit_by_timeout:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_idx = -1
                continue

        if (not in_position) and entry_cond_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_idx = i

    entries = entries & ~exits

    return entries, exits