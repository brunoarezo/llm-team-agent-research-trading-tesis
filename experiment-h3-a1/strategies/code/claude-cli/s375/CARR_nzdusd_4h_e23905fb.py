import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (7, 28, "int"),
    "n_med": (20, 80, "int"),
    "k_vol": (1.1, 2.5, "float"),
    "n_ma": (10, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, n_med, k_vol, n_ma):
    n_atr = int(n_atr)
    n_med = int(n_med)
    n_ma = int(n_ma)

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    # mediana del ATR calculada solo con barras cerradas: se desplaza una barra
    atr_median = atr.shift(1).rolling(window=n_med, min_periods=n_med).median()
    vol_ratio = atr / atr_median

    ma = df["close"].rolling(window=n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["vol_ratio"] = vol_ratio
    out["ma"] = ma
    out["vol_regime_ok"] = vol_ratio < k_vol
    out["trend_ok"] = df["close"] > ma

    return out


def generate_signals(df, n_atr, n_med, k_vol, n_ma):
    ind = indicators(df, n_atr, n_med, k_vol, n_ma)

    valid = ind["atr"].notna() & ind["atr_median"].notna() & ind["ma"].notna()

    entries = valid & ind["vol_regime_ok"] & ind["trend_ok"]
    exits = valid & (~ind["vol_regime_ok"] | ~ind["trend_ok"])

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits