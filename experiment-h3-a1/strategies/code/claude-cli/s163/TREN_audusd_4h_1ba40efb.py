import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 80, "int"),
    "er_len": (5, 30, "int"),
    "er_min": (0.15, 0.55, "float"),
    "don_n": (10, 60, "int"),
    "don_exit": (5, 40, "int"),
}


def indicators(df, ma_len, er_len, er_min, don_n, don_exit):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    net_change = (close - close.shift(er_len)).abs()
    path_sum = close.diff().abs().rolling(er_len, min_periods=er_len).sum()
    efficiency_ratio = net_change / path_sum.replace(0.0, np.nan)

    donchian_high = close.shift(1).rolling(don_n, min_periods=don_n).max()
    donchian_exit_low = close.shift(1).rolling(don_exit, min_periods=don_exit).min()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["efficiency_ratio"] = efficiency_ratio
    out["donchian_high"] = donchian_high
    out["donchian_exit_low"] = donchian_exit_low
    out["er_min_level"] = er_min
    return out


def generate_signals(df, ma_len, er_len, er_min, don_n, don_exit):
    close = df["close"]
    ind = indicators(df, ma_len, er_len, er_min, don_n, don_exit)

    entries = (
        (close > ind["ma"])
        & (ind["efficiency_ratio"] > er_min)
        & (close > ind["donchian_high"])
    )

    exits = (close < ind["donchian_exit_low"]) | (close < ind["ma"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits