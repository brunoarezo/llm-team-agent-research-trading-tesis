import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_window": (10, 60, "int"),
    "rank_window": (200, 750, "int"),
    "pct_thresh": (0.20, 0.50, "float"),
    "exit_pct": (0.45, 0.80, "float"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, rv_window, rank_window, pct_thresh, exit_pct, max_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(rv_window).std()
    rv_prev = rv.shift(rv_window)

    rv_rank = rv.rolling(rank_window).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_prev"] = rv_prev
    out["rv_rank"] = rv_rank
    out["rv_falling"] = rv < rv_prev
    return out


def generate_signals(df, rv_window, rank_window, pct_thresh, exit_pct, max_hold):
    ind = indicators(df, rv_window, rank_window, pct_thresh, exit_pct, max_hold)

    rv_rank = ind["rv_rank"]
    rv_falling = ind["rv_falling"]

    raw_entry = (rv_rank < pct_thresh) & rv_falling
    raw_exit_condition = rv_rank > exit_pct

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.values
    exit_cond_vals = raw_exit_condition.values
    valid_vals = rv_rank.notna().values

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if exit_cond_vals[i] or bars_in_position >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if valid_vals[i] and entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits