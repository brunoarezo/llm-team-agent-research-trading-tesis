import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_n": (20, 120, "int"),
    "pct_rango": (0.10, 0.50, "float"),
    "umbral_act": (0.5, 1.2, "float"),
    "ma_n": (20, 150, "int"),
}


def indicators(df, atr_n, vol_n, pct_rango, umbral_act, ma_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    rango_rel = atr / close

    vol_media = volume.rolling(vol_n, min_periods=vol_n).mean()
    act_rel = volume / vol_media

    rango_rel_pct = rango_rel.rolling(vol_n, min_periods=vol_n).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["act_rel"] = act_rel
    out["rango_rel_pct"] = rango_rel_pct
    out["ma"] = ma
    return out


def generate_signals(df, atr_n, vol_n, pct_rango, umbral_act, ma_n):
    ind = indicators(df, atr_n, vol_n, pct_rango, umbral_act, ma_n)

    close = df["close"]

    contraccion_rango = ind["rango_rel_pct"] < pct_rango
    contraccion_actividad = ind["act_rel"] < umbral_act
    sesgo_alcista = close > ind["ma"]

    entries = contraccion_rango & contraccion_actividad & sesgo_alcista
    entries = entries.fillna(False)

    exits = close < ind["ma"]
    exits = exits.fillna(False)

    return entries, exits