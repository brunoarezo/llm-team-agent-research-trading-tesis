import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_largo": (20, 120, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
}


def indicators(df, sma_largo, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_largo, min_periods=sma_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_corto = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_largo = tr.rolling(100, min_periods=100).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["tr"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["atr_ratio"] = atr_corto / atr_largo
    return out


def generate_signals(df, sma_largo, atr_n, atr_mult):
    ind = indicators(df, sma_largo, atr_n, atr_mult)
    close = df["close"]

    idx = df.index
    is_last_of_day = idx.to_series(index=idx).dt.date.values[:-1] != idx.to_series(index=idx).dt.date.values[1:]
    is_last_of_day = np.append(is_last_of_day, True)
    is_last_of_day = pd.Series(is_last_of_day, index=idx)

    trend_ok = close > ind["sma"]
    vol_ok = ind["atr_corto"] <= (atr_mult * ind["atr_largo"])

    entries = (is_last_of_day & trend_ok & vol_ok).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(1).fillna(False).astype(bool)

    return entries, exits