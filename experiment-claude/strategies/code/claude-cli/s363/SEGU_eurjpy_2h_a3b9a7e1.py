import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (150, 350, "int"),
    "ma_corto": (10, 35, "int"),
    "ret_n": (2, 8, "int"),
    "atr_n": (30, 90, "int"),
    "k": (0.5, 2.0, "float"),
}


def indicators(df, ma_largo, ma_corto, ret_n, atr_n, k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_largo_s = close.rolling(ma_largo).mean()
    ma_corto_s = close.rolling(ma_corto).mean()

    slope_n = max(int(round(ma_largo / 6)), 2)
    ma_largo_slope = ma_largo_s - ma_largo_s.shift(slope_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_rel = (tr.rolling(atr_n).mean()) / close

    ret_norm = (close / close.shift(ret_n) - 1) / atr_rel

    low_not_new_min = low >= low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ma_largo"] = ma_largo_s
    out["ma_corto"] = ma_corto_s
    out["ma_largo_slope"] = ma_largo_slope
    out["atr_rel"] = atr_rel
    out["ret_norm"] = ret_norm
    out["low_not_new_min"] = low_not_new_min.astype(float)

    return out


def generate_signals(df, ma_largo, ma_corto, ret_n, atr_n, k):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_largo, ma_corto, ret_n, atr_n, k)

    regimen_carry = (ind["ma_largo_slope"] > 0) & (close > ind["ma_largo"])

    retroceso = (close < ind["ma_corto"]) & (ind["ret_norm"] <= -k)

    confirmacion = low >= low.shift(1)

    entries = (regimen_carry & retroceso & confirmacion).fillna(False)

    salida_cierre_retroceso = close >= ind["ma_corto"]
    ruptura_regimen = close < ind["ma_largo"]

    exits = (salida_cierre_retroceso | ruptura_regimen).fillna(False)

    return entries, exits