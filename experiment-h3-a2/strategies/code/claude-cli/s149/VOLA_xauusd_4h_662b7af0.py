import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "rank_n": (50, 300, "int"),
    "pct": (0.05, 0.35, "float"),
    "trend_n": (20, 200, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vol_n, rank_n, pct, trend_n, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=vol_n, min_periods=vol_n).std()

    rv_pct_rank = rv.rolling(window=rank_n, min_periods=rank_n).apply(
        lambda x: (x[-1] <= x).mean(), raw=True
    )

    rv_median = rv.rolling(window=rank_n, min_periods=rank_n).median()

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "rv": rv,
            "rv_pct_rank": rv_pct_rank,
            "rv_median": rv_median,
            "sma_trend": sma_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, rank_n, pct, trend_n, hold_max):
    ind = indicators(df, vol_n, rank_n, pct, trend_n, hold_max)
    close = df["close"]

    rv = ind["rv"]
    rv_pct_rank = ind["rv_pct_rank"]
    rv_median = ind["rv_median"]
    sma_trend = ind["sma_trend"]

    valid = rv.notna() & rv_pct_rank.notna() & rv_median.notna() & sma_trend.notna()

    compression = rv_pct_rank <= pct
    uptrend = close > sma_trend
    entry_cond = (compression & uptrend & valid).fillna(False)

    expansion_cond = (rv > rv_median).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_vals = entry_cond.to_numpy()
    expansion_vals = expansion_cond.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if expansion_vals[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits