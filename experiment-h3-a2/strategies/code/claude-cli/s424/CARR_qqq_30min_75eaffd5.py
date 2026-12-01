import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_window": (5, 60, "int"),
    "rv_pct": (20, 60, "float"),
    "rv_lookback": (150, 1200, "int"),
    "ma_slow": (30, 220, "int"),
}


def indicators(df, rv_window, rv_pct, rv_lookback, ma_slow):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    rv = (log_ret ** 2).rolling(window=rv_window, min_periods=rv_window).sum()

    rv_entry_thresh = rv.rolling(window=rv_lookback, min_periods=rv_lookback).quantile(rv_pct / 100.0)
    rv_exit_thresh = rv.rolling(window=rv_lookback, min_periods=rv_lookback).quantile(0.70)

    ma = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_entry_thresh"] = rv_entry_thresh
    out["rv_exit_thresh"] = rv_exit_thresh
    out["ma_slow"] = ma
    return out


def generate_signals(df, rv_window, rv_pct, rv_lookback, ma_slow):
    ind = indicators(df, rv_window, rv_pct, rv_lookback, ma_slow)
    close = df["close"]

    rv = ind["rv"]
    rv_entry_thresh = ind["rv_entry_thresh"]
    rv_exit_thresh = ind["rv_exit_thresh"]
    ma = ind["ma_slow"]

    valid = rv.notna() & rv_entry_thresh.notna() & rv_exit_thresh.notna() & ma.notna()

    cheap_vol = rv < rv_entry_thresh
    above_ma = close > ma
    entries = valid & cheap_vol & above_ma

    expensive_vol = rv > rv_exit_thresh
    below_ma = close < ma
    exits = valid & (expensive_vol | below_ma)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits