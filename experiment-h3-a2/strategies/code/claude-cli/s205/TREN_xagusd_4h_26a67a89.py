import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_corta": (10, 40, "int"),
    "ma_larga": (40, 120, "int"),
    "atr_n": (7, 21, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_corta, ma_larga, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_mediana = atr.rolling(ma_larga, min_periods=ma_larga).median()

    sma_corta = close.rolling(ma_corta, min_periods=ma_corta).mean()
    sma_larga = close.rolling(ma_larga, min_periods=ma_larga).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["sma_corta"] = sma_corta
    out["sma_larga"] = sma_larga
    return out


def generate_signals(df, ma_corta, ma_larga, atr_n, hold_max):
    ind = indicators(df, ma_corta, ma_larga, atr_n, hold_max)
    close = df["close"]

    entry_cond = (
        (close > ind["sma_larga"])
        & (ind["sma_corta"] > ind["sma_larga"])
        & (ind["atr"] < ind["atr_mediana"])
        & (close > close.shift(1))
    ).fillna(False)

    exit_price_cond = (close < ind["sma_corta"]).fillna(False)

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_price_cond.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if bool(exit_arr[i]) or bars_in_position >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if bool(entry_arr[i]):
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits