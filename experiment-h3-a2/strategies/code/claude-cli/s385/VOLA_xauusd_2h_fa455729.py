import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_corto": (5, 20, "int"),
    "pctl_bajo": (10.0, 40.0, "float"),
    "vent_pctl": (40, 150, "int"),
    "sma_largo": (30, 150, "int"),
    "hold_max": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_corto, pctl_bajo, vent_pctl, sma_largo, hold_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_corto, min_periods=atr_corto).mean()

    pctl_rank = atr.rolling(vent_pctl, min_periods=vent_pctl).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )
    atr_mediana = atr.rolling(vent_pctl, min_periods=vent_pctl).median()
    sma = df["close"].rolling(sma_largo, min_periods=sma_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentil"] = pctl_rank
    out["atr_mediana"] = atr_mediana
    out["sma_largo"] = sma
    out["close_sube"] = df["close"] > df["close"].shift(1)
    return out


def generate_signals(df, atr_corto, pctl_bajo, vent_pctl, sma_largo, hold_max):
    ind = indicators(df, atr_corto, pctl_bajo, vent_pctl, sma_largo, hold_max)

    compresion = ind["atr_percentil"] <= pctl_bajo
    estructura_alcista = df["close"] > ind["sma_largo"]
    confirmacion = ind["close_sube"]

    valid = ind["atr_percentil"].notna() & ind["sma_largo"].notna()

    entries = compresion & estructura_alcista & confirmacion & valid
    entries = entries.fillna(False)

    reexpansion = ind["atr"] > ind["atr_mediana"]
    pierde_sma = df["close"] < ind["sma_largo"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_in_pos = 0
    entries_arr = entries.values
    reexp_arr = reexpansion.fillna(False).values
    pierde_arr = pierde_sma.fillna(False).values

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if reexp_arr[i] or pierde_arr[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    return entries, exits