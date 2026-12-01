import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k": (1.2, 3.0, "float"),
    "imp_n": (2, 8, "int"),
    "atr_mult": (0.8, 2.5, "float"),
    "trend_n": (80, 250, "int"),
}


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, ma_n, k, imp_n, atr_mult, trend_n):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - k * std

    atr14 = _atr(df, 14)
    impulse_ret = close.pct_change(imp_n)
    impulse_thresh = atr_mult * (atr14 / close)

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["atr14"] = atr14
    out["impulse_ret"] = impulse_ret
    out["impulse_thresh"] = impulse_thresh
    out["trend_ma"] = trend_ma
    out["dist_to_band"] = close - lower_band
    return out


def generate_signals(df, ma_n, k, imp_n, atr_mult, trend_n):
    close = df["close"]
    ind = indicators(df, ma_n, k, imp_n, atr_mult, trend_n)

    below_band = close < ind["lower_band"]
    vertical_drop = (ind["impulse_ret"] < 0) & (ind["impulse_ret"].abs() > ind["impulse_thresh"])
    uptrend = close > ind["trend_ma"]

    valid = ind["ma"].notna() & ind["impulse_ret"].notna() & ind["trend_ma"].notna()

    entries = below_band & vertical_drop & uptrend & valid
    entries = entries.fillna(False)

    exits = (close > ind["ma"]) & ind["ma"].notna()
    exits = exits.fillna(False)

    return entries, exits