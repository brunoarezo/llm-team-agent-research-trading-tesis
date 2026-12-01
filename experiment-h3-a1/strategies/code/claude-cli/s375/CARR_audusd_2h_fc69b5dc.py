import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_corto": (5, 20, "int"),
    "atr_largo": (60, 150, "int"),
    "mult_calma": (1.0, 2.5, "float"),
    "sma_largo": (100, 250, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_corto, atr_largo, mult_calma, sma_largo):
    tr = _true_range(df)

    atr_corto_val = tr.rolling(window=atr_corto, min_periods=atr_corto).mean()
    tr_mediana_larga = tr.rolling(window=atr_largo, min_periods=atr_largo).median()
    umbral_calma = tr_mediana_larga * mult_calma

    sma = df["close"].rolling(window=sma_largo, min_periods=sma_largo).mean()

    calma = atr_corto_val < umbral_calma
    tendencia_ok = df["close"] > sma

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_corto_val"] = atr_corto_val
    out["tr_mediana_larga"] = tr_mediana_larga
    out["umbral_calma"] = umbral_calma
    out["sma_largo_val"] = sma
    out["calma"] = calma.astype(float)
    out["tendencia_ok"] = tendencia_ok.astype(float)

    return out


def generate_signals(df, atr_corto, atr_largo, mult_calma, sma_largo):
    ind = indicators(df, atr_corto, atr_largo, mult_calma, sma_largo)

    calma = ind["calma"].astype(bool)
    tendencia_ok = ind["tendencia_ok"].astype(bool)

    valido = ind["atr_corto_val"].notna() & ind["tr_mediana_larga"].notna() & ind["sma_largo_val"].notna()

    entries = calma & tendencia_ok & valido
    exits = ((~calma) | (~tendencia_ok)) & valido

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits