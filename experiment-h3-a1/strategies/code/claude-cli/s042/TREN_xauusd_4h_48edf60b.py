import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hh_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "d_max": (0.15, 1.2, "float"),
    "trend_n": (30, 150, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hh_n, atr_n, d_max, trend_n, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    hh = df["high"].rolling(hh_n, min_periods=hh_n).max()
    drawdown_atr = (hh - df["close"]) / atr

    trend_ma = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    lag = max(int(trend_n / 4), 1)
    trend_ma_lag = trend_ma.shift(lag)
    trend_rising = trend_ma > trend_ma_lag

    tr_fast = tr.rolling(5, min_periods=5).mean()
    tr_slow = tr.rolling(atr_n, min_periods=atr_n).mean()
    vol_contraction = tr_fast < tr_slow

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["hh"] = hh
    out["drawdown_atr"] = drawdown_atr
    out["trend_ma"] = trend_ma
    out["trend_ma_lag"] = trend_ma_lag
    out["trend_rising"] = trend_rising
    out["tr_fast"] = tr_fast
    out["tr_slow"] = tr_slow
    out["vol_contraction"] = vol_contraction
    return out


def generate_signals(df, hh_n, atr_n, d_max, trend_n, stop_atr):
    ind = indicators(df, hh_n, atr_n, d_max, trend_n, stop_atr)

    shallow_pullback = (ind["drawdown_atr"] > 0) & (ind["drawdown_atr"] < d_max)
    above_trend = df["close"] > ind["trend_ma"]
    trend_alive = ind["trend_rising"]
    contracted_range = ind["vol_contraction"]

    valid = (
        ind["atr"].notna()
        & ind["hh"].notna()
        & ind["trend_ma"].notna()
        & ind["trend_ma_lag"].notna()
        & ind["tr_slow"].notna()
    )

    entries = (
        shallow_pullback
        & above_trend
        & trend_alive
        & contracted_range
        & valid
    ).fillna(False)

    trend_break = (df["close"] < ind["trend_ma"]) & ind["trend_ma"].notna()
    stop_break = (ind["drawdown_atr"] > stop_atr) & ind["drawdown_atr"].notna()

    exits = (trend_break | stop_break).fillna(False)

    return entries, exits