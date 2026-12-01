import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "q_low": (0.05, 0.4, "float"),
    "n_hist": (100, 1000, "int"),
    "give_atr": (1.0, 4.0, "float"),
}


def indicators(df, n_vol, q_low, n_hist, give_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(n_vol).std()

    rv_quantile = rv.rolling(n_hist).quantile(q_low)
    rv_median = rv.rolling(n_hist).median()

    roll_high_max = high.rolling(n_vol).max()

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_prev"] = rv.shift(1)
    out["rv_quantile_prev"] = rv_quantile.shift(1)
    out["rv_median"] = rv_median
    out["roll_high_max_prev"] = roll_high_max.shift(1)
    out["atr"] = atr
    return out


def generate_signals(df, n_vol, q_low, n_hist, give_atr):
    close = df["close"]
    ind = indicators(df, n_vol, q_low, n_hist, give_atr)

    rv = ind["rv"]
    rv_prev = ind["rv_prev"]
    rv_quantile_prev = ind["rv_quantile_prev"]
    rv_median = ind["rv_median"]
    roll_high_max_prev = ind["roll_high_max_prev"]
    atr = ind["atr"]

    was_compressed = rv_prev < rv_quantile_prev
    breaks_range = close > roll_high_max_prev
    expansion_underway = rv > rv_prev

    entries = was_compressed & breaks_range & expansion_underway
    entries = entries.fillna(False)

    vol_exhausted = rv < rv_median

    running_max_close = close.cummax()
    stop_level = running_max_close - give_atr * atr
    stop_hit = close < stop_level

    exits = (vol_exhausted | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits