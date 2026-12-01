import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 400, "int"),
    "ventana_pendiente": (20, 120, "int"),
}


def indicators(df_a, df_b, ventana, ventana_pendiente):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    media_pasada = media.shift(ventana_pendiente)
    pendiente = media - media_pasada

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["pendiente"] = pendiente
    return out


def generate_signals(df_a, df_b, ventana, ventana_pendiente):
    ind = indicators(df_a, df_b, ventana, ventana_pendiente)
    spread = ind["spread"]
    media = ind["media"]
    pendiente = ind["pendiente"]

    valido = media.notna() & pendiente.notna()

    caro = spread > media
    barato = spread < media
    pendiente_positiva = pendiente > 0
    pendiente_negativa = pendiente < 0

    entradas_largo = valido & caro & pendiente_positiva
    entradas_corto = valido & barato & pendiente_negativa

    salidas_largo = valido & (~caro | pendiente_negativa)
    salidas_corto = valido & (~barato | pendiente_positiva)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto