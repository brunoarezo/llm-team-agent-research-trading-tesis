import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_bars": (10, 40, "int"),
    "regime_q": (0.3, 0.7, "float"),
    "drop_bars": (3, 20, "int"),
    "entry_k": (0.5, 3.0, "float"),
    "exit_ma": (5, 30, "int"),
}


def indicators(df, vol_bars, regime_q, drop_bars, entry_k, exit_ma):
    close = df["close"]
    log_close = np.log(close)
    log_ret = log_close.diff()

    v = log_ret.rolling(vol_bars).std()
    regime_thr = v.rolling(500, min_periods=vol_bars).quantile(regime_q)

    c = log_close - log_close.shift(drop_bars)
    threshold = -entry_k * v * np.sqrt(drop_bars)

    ma_exit = close.rolling(exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["v"] = v
    out["regime_thr"] = regime_thr
    out["c"] = c
    out["threshold"] = threshold
    out["ma_exit"] = ma_exit
    return out


def generate_signals(df, vol_bars, regime_q, drop_bars, entry_k, exit_ma):
    close = df["close"]
    ind = indicators(df, vol_bars, regime_q, drop_bars, entry_k, exit_ma)

    compressed = ind["v"] < ind["regime_thr"]
    drop_condition = ind["c"] < ind["threshold"]
    still_bearish = close < close.shift(1)

    entries = compressed & drop_condition & still_bearish
    entries = entries.fillna(False)

    exits = close > ind["ma_exit"]
    exits = exits.fillna(False)

    return entries, exits