import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_mom": (20, 100, "int"),
    "ventana_media": (10, 60, "int"),
    "ventana_media_salida": (10, 60, "int"),
}


def _spread(df_a, df_b):
    # s = log(nzdusd) + log(usdcad) => equivalente a log(nzdusd/cadusd)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    idx = log_a.index.intersection(log_b.index)
    log_a = log_a.reindex(idx)
    log_b = log_b.reindex(idx)
    s = log_a + log_b
    return s


def indicators(df_a, df_b, ventana_mom, ventana_media, ventana_media_salida):
    s = _spread(df_a, df_b)

    momentum = s - s.shift(ventana_mom)
    media_entrada = s.rolling(ventana_media).mean()
    media_salida = s.rolling(ventana_media_salida).mean()

    momentum_prev = momentum.shift(1)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["momentum"] = momentum
    out["momentum_prev"] = momentum_prev
    out["media_entrada"] = media_entrada
    out["media_salida"] = media_salida
    out["spread_sobre_media_entrada"] = s > media_entrada
    out["spread_bajo_media_entrada"] = s < media_entrada
    out["spread_sobre_media_salida"] = s > media_salida
    out["spread_bajo_media_salida"] = s < media_salida

    return out


def generate_signals(df_a, df_b, ventana_mom, ventana_media, ventana_media_salida):
    ind = indicators(df_a, df_b, ventana_mom, ventana_media, ventana_media_salida)

    momentum = ind["momentum"]
    momentum_prev = ind["momentum_prev"]
    s = ind["spread"]
    media_entrada = ind["media_entrada"]
    media_salida = ind["media_salida"]

    valid = momentum.notna() & momentum_prev.notna() & media_entrada.notna() & media_salida.notna()

    # Entradas: spread barato / caro según continuación de momentum
    entradas_largo = valid & (momentum > 0) & (s > media_entrada)
    entradas_corto = valid & (momentum < 0) & (s < media_entrada)

    # Aseguramos exclusividad (por construcción ya lo son, pero se refuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    # Salidas: cambio de signo del momentum (cruce con el valor previo)
    momentum_cambia_a_negativo = (momentum_prev > 0) & (momentum <= 0)
    momentum_cambia_a_positivo = (momentum_prev < 0) & (momentum >= 0)

    # Salidas: cruce de s con su media de salida en contra de la posición
    cruce_bajo_media_salida = (s < media_salida) & valid
    cruce_sobre_media_salida = (s > media_salida) & valid

    salidas_largo = valid & (momentum_cambia_a_negativo | cruce_bajo_media_salida)
    salidas_corto = valid & (momentum_cambia_a_positivo | cruce_sobre_media_salida)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto