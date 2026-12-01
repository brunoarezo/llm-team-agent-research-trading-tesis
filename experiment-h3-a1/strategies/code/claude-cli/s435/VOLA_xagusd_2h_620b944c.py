import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rv_window": (8, 60, "int"),
    "rv_pct": (0.6, 0.95, "float"),
    "max_hold": (5, 30, "int"),
}


def indicators(df, rv_window, rv_pct, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    log_ret = np.log(close / prev_close)

    realized_vol = log_ret.rolling(window=rv_window, min_periods=rv_window).std()

    hist_window = rv_window * 30
    rv_rank_pct = realized_vol.rolling(window=hist_window, min_periods=rv_window).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) if len(x) > 0 else np.nan,
        raw=False,
    )
    rv_rolling_median = realized_vol.rolling(window=hist_window, min_periods=rv_window).median()

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    avg_true_range = true_range.rolling(window=rv_window, min_periods=rv_window).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["rv_rank_pct"] = rv_rank_pct
    out["rv_rolling_median"] = rv_rolling_median
    out["true_range"] = true_range
    out["avg_true_range"] = avg_true_range
    return out


def generate_signals(df, rv_window, rv_pct, max_hold):
    ind = indicators(df, rv_window, rv_pct, max_hold)

    close = df["close"]
    prev_close = close.shift(1)

    high_vol_regime = ind["rv_rank_pct"] >= rv_pct
    range_contracted = ind["true_range"] < ind["avg_true_range"]
    price_up = close > prev_close

    valid = (
        ind["realized_vol"].notna()
        & ind["rv_rank_pct"].notna()
        & ind["avg_true_range"].notna()
        & ind["rv_rolling_median"].notna()
        & prev_close.notna()
    )

    entry_signal = high_vol_regime & range_contracted & price_up & valid

    vol_normalized = ind["realized_vol"] < ind["rv_rolling_median"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entry_signal.to_numpy()
    norm_arr = vol_normalized.fillna(False).to_numpy()
    valid_arr = valid.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            normalized_now = bool(norm_arr[i]) if valid_arr[i] else False
            if normalized_now or bars_held >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits