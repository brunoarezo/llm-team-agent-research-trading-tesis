import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback_n": (50, 300, "int"),
    "comp_pct": (5.0, 40.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def _rolling_pct_rank(series, window):
    # Percentil (0-100) del ultimo valor de cada ventana dentro de esa
    # misma ventana (solo usa datos pasados y el valor actual, sin fuga).
    def _rank(x):
        if np.isnan(x[-1]):
            return np.nan
        return (x <= x[-1]).mean() * 100.0

    return series.rolling(window).apply(_rank, raw=True)


def indicators(df, atr_n, lookback_n, comp_pct):
    atr_n = int(atr_n)
    lookback_n = int(lookback_n)

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    atr_pct_rank = _rolling_pct_rank(atr, lookback_n)

    breakout_level = df["high"].rolling(atr_n).max().shift(1)
    tr_median = tr.rolling(atr_n).median()
    close_mean = df["close"].rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["breakout_level"] = breakout_level
    out["tr_median"] = tr_median
    out["close_mean"] = close_mean
    return out


def generate_signals(df, atr_n, lookback_n, comp_pct):
    ind = indicators(df, atr_n, lookback_n, comp_pct)

    is_compressed = ind["atr_pct_rank"] <= comp_pct
    is_breakout = df["close"] > ind["breakout_level"]

    entries = (is_compressed & is_breakout).fillna(False)

    exit_range_exhaustion = ind["true_range"] < ind["tr_median"]
    exit_below_mean = df["close"] < ind["close_mean"]

    exits = (exit_range_exhaustion | exit_below_mean).fillna(False)

    return entries, exits