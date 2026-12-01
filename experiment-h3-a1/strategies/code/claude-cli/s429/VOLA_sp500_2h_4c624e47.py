import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 30, "int"),
    "pct_window": (150, 500, "int"),
    "vol_pct": (0.75, 0.9, "float"),
    "max_hold_bars": (8, 25, "int"),
}


def indicators(df, vol_window, pct_window, vol_pct, max_hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=vol_window, min_periods=vol_window).std()
    rv_prev = rv.shift(1)

    rv_rank = rv.rolling(window=pct_window, min_periods=pct_window).rank(pct=True)
    rv_median = rv.rolling(window=pct_window, min_periods=pct_window).median()

    threshold_ok = rv_rank > vol_pct
    expansion_stopped = rv <= rv_prev
    bar_up = df["close"] > df["open"]

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_prev"] = rv_prev
    out["rv_rank"] = rv_rank
    out["rv_median"] = rv_median
    out["threshold_ok"] = threshold_ok
    out["expansion_stopped"] = expansion_stopped
    out["bar_up"] = bar_up
    return out


def generate_signals(df, vol_window, pct_window, vol_pct, max_hold_bars):
    ind = indicators(df, vol_window, pct_window, vol_pct, max_hold_bars)

    raw_entry = (
        ind["threshold_ok"].fillna(False)
        & ind["expansion_stopped"].fillna(False)
        & ind["bar_up"].fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    rv = ind["rv"].values
    rv_median = ind["rv_median"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            normalized = (
                not np.isnan(rv[i])
                and not np.isnan(rv_median[i])
                and rv[i] < rv_median[i]
            )
            timed_out = bars_in_pos >= max_hold_bars
            if normalized or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits