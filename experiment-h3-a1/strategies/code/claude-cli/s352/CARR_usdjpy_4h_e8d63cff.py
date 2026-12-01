import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tendencia": (50, 300, "int"),
    "ventana_corta": (5, 30, "int"),
    "k_retroceso": (0.5, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, ventana_tendencia, ventana_corta, k_retroceso, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(ventana_tendencia, min_periods=ventana_tendencia).mean()
    sma_corta = close.rolling(ventana_corta, min_periods=ventana_corta).mean()
    std_corta = close.rolling(ventana_corta, min_periods=ventana_corta).std()
    banda_inferior = sma_corta - k_retroceso * std_corta

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_corta"] = sma_corta
    out["std_corta"] = std_corta
    out["banda_inferior"] = banda_inferior
    out["estructura_intacta"] = close > sma_tendencia
    out["retroceso"] = close < banda_inferior
    return out


def generate_signals(df, ventana_tendencia, ventana_corta, k_retroceso, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_tendencia, ventana_corta, k_retroceso, hold_max)

    sma_tendencia = ind["sma_tendencia"]
    sma_corta = ind["sma_corta"]
    banda_inferior = ind["banda_inferior"]

    estructura_intacta = close > sma_tendencia
    retroceso = close < banda_inferior

    entradas_raw = (estructura_intacta & retroceso).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if bool(entradas_raw.iloc[i]):
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1

            cierre_retroceso = close.iloc[i] >= sma_corta.iloc[i] if pd.notna(sma_corta.iloc[i]) else False
            rotura_estructura = close.iloc[i] < sma_tendencia.iloc[i] if pd.notna(sma_tendencia.iloc[i]) else False
            tiempo_agotado = barras_en_posicion >= hold_max

            if cierre_retroceso or rotura_estructura or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits