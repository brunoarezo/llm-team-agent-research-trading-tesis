import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (3, 15, "int"),
    "atr_slow": (15, 60, "int"),
    "contract_ratio": (0.3, 0.8, "float"),
    "expand_ratio": (0.9, 1.6, "float"),
    "ma_trend": (20, 150, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_fast, atr_slow, contract_ratio, expand_ratio, ma_trend):
    tr = _true_range(df)
    atr_f = tr.rolling(atr_fast, min_periods=atr_fast).mean()
    atr_s = tr.rolling(atr_slow, min_periods=atr_slow).mean()
    ratio = atr_f / atr_s
    trend_ma = df["close"].rolling(ma_trend, min_periods=ma_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_fast"] = atr_f
    out["atr_slow"] = atr_s
    out["ratio"] = ratio
    out["trend_ma"] = trend_ma
    out["above_trend"] = df["close"] > trend_ma
    return out


def generate_signals(df, atr_fast, atr_slow, contract_ratio, expand_ratio, ma_trend):
    ind = indicators(df, atr_fast, atr_slow, contract_ratio, expand_ratio, ma_trend)

    ratio = ind["ratio"]
    above_trend = ind["above_trend"]

    entries = (ratio < contract_ratio) & above_trend
    entries = entries.fillna(False)

    expand_exit = ratio > expand_ratio
    expand_exit = expand_exit.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    hold_max = atr_slow * 3  # límite de tiempo ligado a la escala temporal del indicador lento

    entries_arr = entries.to_numpy()
    expand_arr = expand_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if expand_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits