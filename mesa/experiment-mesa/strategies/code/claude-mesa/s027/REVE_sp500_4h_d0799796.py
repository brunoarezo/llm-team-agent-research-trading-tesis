import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_banda": (10, 30, "int"),
    "k_sigma": (0.5, 2.0, "float"),
    "hold": (5, 15, "int"),
}


def indicators(df, w_banda, k_sigma, hold):
    close = df["close"]
    low = df["low"]

    sma200 = close.rolling(window=200, min_periods=200).mean()

    ret = close.pct_change()
    sma_banda = close.rolling(window=w_banda, min_periods=w_banda).mean()
    std_banda = ret.rolling(window=w_banda, min_periods=w_banda).std()

    descuento_umbral = sma_banda - k_sigma * std_banda * close

    min_desc = low < low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma200"] = sma200
    out["sma_banda"] = sma_banda
    out["std_banda"] = std_banda
    out["descuento_umbral"] = descuento_umbral
    out["below_sma200"] = close < sma200
    out["min_descendente"] = min_desc.astype(float)

    return out


def generate_signals(df, w_banda, k_sigma, hold):
    close = df["close"]
    low = df["low"]

    sma200 = close.rolling(window=200, min_periods=200).mean()

    ret = close.pct_change()
    sma_banda = close.rolling(window=w_banda, min_periods=w_banda).mean()
    std_banda = ret.rolling(window=w_banda, min_periods=w_banda).std()

    cond_regimen = close < sma200
    cond_descuento = close < (sma_banda - k_sigma * std_banda * close)
    cond_min_desc = low < low.shift(1)

    signal = cond_regimen & cond_descuento & cond_min_desc
    signal = signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None

    for i in range(n):
        if not in_position:
            if signal.iloc[i]:
                entry_i = i + 1
                if entry_i < n:
                    entries.iloc[entry_i] = True
                    in_position = True
                    entry_idx = entry_i
        else:
            if i == entry_idx + hold:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None

    if in_position and entry_idx is not None:
        exit_i = entry_idx + hold
        if exit_i < n:
            exits.iloc[exit_i] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits