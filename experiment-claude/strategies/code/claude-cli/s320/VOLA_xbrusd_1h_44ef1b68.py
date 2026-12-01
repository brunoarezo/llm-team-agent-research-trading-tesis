import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "break_n": (10, 60, "int"),
    "trend_n": (50, 200, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, atr_n, comp_pct, break_n, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_rank_pct = atr.rolling(250, min_periods=50).apply(
        lambda x: (x[:-1] < x[-1]).sum() / max(len(x) - 1, 1) * 100.0,
        raw=True,
    )

    breakout_hi = high.rolling(break_n, min_periods=break_n).max()
    breakout_lo = low.rolling(break_n, min_periods=break_n).min()

    trend_sma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rank_pct"] = atr_rank_pct
    out["breakout_hi"] = breakout_hi
    out["breakout_lo"] = breakout_lo
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, atr_n, comp_pct, break_n, trend_n, hold_max):
    ind = indicators(df, atr_n, comp_pct, break_n, trend_n, hold_max)
    close = df["close"]

    atr_rank_prev = ind["atr_rank_pct"].shift(1)
    breakout_hi_prev = ind["breakout_hi"].shift(1)
    breakout_lo_prev = ind["breakout_lo"].shift(1)

    compressed = atr_rank_prev < comp_pct
    broke_up = close > breakout_hi_prev
    above_trend = close > ind["trend_sma"]

    entries = (compressed & broke_up & above_trend).fillna(False)

    exit_trend = (close < ind["trend_sma"]).fillna(False)
    exit_break = (close < breakout_lo_prev).fillna(False)

    n = len(df)
    exits = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy()
    exit_trend_arr = exit_trend.to_numpy()
    exit_break_arr = exit_break.to_numpy()

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exit_trend_arr[i] or exit_break_arr[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits, index=df.index)
    return entries, exits