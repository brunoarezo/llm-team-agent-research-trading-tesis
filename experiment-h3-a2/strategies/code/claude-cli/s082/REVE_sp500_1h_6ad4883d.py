import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (60, 300, "int"),
    "ma_corto": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "n_caida": (2, 15, "int"),
    "k_atr": (0.5, 3.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, ma_largo, ma_corto, atr_n, n_caida, k_atr):
    close = df["close"]
    low = df["low"]

    ma_largo_s = close.rolling(ma_largo, min_periods=ma_largo).mean()
    ma_corto_s = close.rolling(ma_corto, min_periods=ma_corto).mean()
    atr = _atr(df, atr_n)

    caida = close - close.shift(n_caida)
    caida_en_atr = -caida / atr

    umbral_caida = k_atr * atr

    min_actual = low
    min_prev = low.shift(1)
    flujo_agotado = (close > min_actual) & (close > min_prev)

    regimen_alcista = close > ma_largo_s

    out = pd.DataFrame(index=df.index)
    out["ma_largo"] = ma_largo_s
    out["ma_corto"] = ma_corto_s
    out["atr"] = atr
    out["caida_absoluta"] = caida
    out["caida_en_atr"] = caida_en_atr
    out["umbral_caida"] = umbral_caida
    out["flujo_agotado"] = flujo_agotado.astype(float)
    out["regimen_alcista"] = regimen_alcista.astype(float)

    return out


def generate_signals(df, ma_largo, ma_corto, atr_n, n_caida, k_atr):
    ind = indicators(df, ma_largo, ma_corto, atr_n, n_caida, k_atr)
    close = df["close"]
    low = df["low"]

    regimen_alcista = close > ind["ma_largo"]
    panico = (-ind["caida_absoluta"]) > ind["umbral_caida"]
    flujo_agotado = (close > low) & (close > low.shift(1))

    entries = regimen_alcista & panico & flujo_agotado
    entries = entries.fillna(False)

    salida_por_recuperacion = close > ind["ma_corto"]
    exits = salida_por_recuperacion.fillna(False)

    return entries, exits