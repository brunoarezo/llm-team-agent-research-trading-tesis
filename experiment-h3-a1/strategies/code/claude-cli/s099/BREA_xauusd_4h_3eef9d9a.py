import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_n": (10, 60, "int"),
    "trend_ma": (30, 150, "int"),
    "exit_n": (5, 40, "int"),
    "atr_stop": (1.5, 5.0, "float"),
}


def indicators(df, breakout_n, trend_ma, exit_n, atr_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prior_high = high.shift(1).rolling(breakout_n).max()
    prior_low_exit = low.shift(1).rolling(exit_n).min()

    ma = close.rolling(trend_ma).mean()
    ma_ref = ma.shift(trend_ma)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high"] = prior_high
    out["prior_low_exit"] = prior_low_exit
    out["ma"] = ma
    out["ma_ref"] = ma_ref
    out["atr"] = atr
    out["trend_up"] = ma > ma_ref
    return out


def generate_signals(df, breakout_n, trend_ma, exit_n, atr_stop):
    close = df["close"]
    ind = indicators(df, breakout_n, trend_ma, exit_n, atr_stop)

    breakout_cond = close > ind["prior_high"]
    trend_cond = (close > ind["ma"]) & ind["trend_up"]

    entries = (breakout_cond & trend_cond).fillna(False)

    exit_breakdown = (close < ind["prior_low_exit"]).fillna(False)

    n = len(df)
    stop_exit = pd.Series(False, index=df.index)
    entry_price = np.nan
    in_position = False

    close_vals = close.values
    atr_vals = ind["atr"].values
    entries_vals = entries.values
    breakdown_vals = exit_breakdown.values
    stop_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            atr_i = atr_vals[i]
            hit_stop = (
                not np.isnan(atr_i)
                and not np.isnan(entry_price)
                and close_vals[i] <= entry_price - atr_stop * atr_i
            )
            if hit_stop or breakdown_vals[i]:
                stop_vals[i] = hit_stop
                in_position = False
                entry_price = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]

    stop_exit = pd.Series(stop_vals, index=df.index)
    exits = (exit_breakdown | stop_exit).fillna(False)

    return entries, exits