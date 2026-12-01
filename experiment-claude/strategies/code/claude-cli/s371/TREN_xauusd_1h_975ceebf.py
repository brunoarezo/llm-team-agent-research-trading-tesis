import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (50, 250, "int"),
    "slope_len": (10, 60, "int"),
    "atr_fast": (3, 20, "int"),
    "atr_slow": (20, 80, "int"),
    "vol_exit": (1.2, 3.0, "float"),
}


def _atr(df, length):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def indicators(df, ma_len, slope_len, atr_fast, atr_slow, vol_exit):
    ma = df["close"].rolling(ma_len, min_periods=ma_len).mean()
    ma_prev = ma.shift(slope_len)
    slope_up = ma > ma_prev

    atr_f = _atr(df, atr_fast)
    atr_s = _atr(df, atr_slow)
    atr_ratio = atr_f / atr_s

    trend_ok = (df["close"] > ma) & slope_up

    out = pd.DataFrame(
        {
            "ma": ma,
            "ma_prev": ma_prev,
            "slope_up": slope_up.astype(float),
            "atr_fast": atr_f,
            "atr_slow": atr_s,
            "atr_ratio": atr_ratio,
            "vol_exit_threshold": pd.Series(vol_exit, index=df.index),
            "trend_ok": trend_ok.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, slope_len, atr_fast, atr_slow, vol_exit):
    ind = indicators(df, ma_len, slope_len, atr_fast, atr_slow, vol_exit)

    trend_ok = ind["trend_ok"] > 0.5
    trend_ok_prev = trend_ok.shift(1).fillna(False)

    entries = trend_ok & (~trend_ok_prev)

    vol_exit_signal = ind["atr_ratio"] > vol_exit
    close_below_ma = df["close"] < ind["ma"]

    exits = vol_exit_signal | close_below_ma

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits