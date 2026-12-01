import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 200, "int"),
    "umbral_entrada": (0.8, 2.5, "float"),
    "umbral_stop": (2.5, 4.5, "float"),
    "max_ratio_regimen": (1.5, 4.0, "float"),
    "horizonte_salida": (10, 40, "int"),
}

_VENTANA_MEDIANA = 500  # ventana larga para la mediana de referencia del regimen de volatilidad
_HORA_INICIO = 14       # inicio de la franja de sesion americana (hora del servidor)
_HORA_FIN = 20          # fin (exclusivo) de la franja de sesion americana
_DIAS_VALIDOS = (2, 3)  # miercoles=2, jueves=3 (dayofweek)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop, max_ratio_regimen, horizonte_salida):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / sigma

    mediana_sigma = sigma.rolling(window=_VENTANA_MEDIANA, min_periods=ventana).median()
    ratio_regimen = sigma / mediana_sigma

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["sigma_spread"] = sigma
    out["z"] = z
    out["mediana_sigma"] = mediana_sigma
    out["ratio_regimen"] = ratio_regimen
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_stop, max_ratio_regimen, horizonte_salida):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop, max_ratio_regimen, horizonte_salida)
    idx = ind.index
    z = ind["z"]
    ratio_regimen = ind["ratio_regimen"]

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    en_ventana_horaria = dow.isin(_DIAS_VALIDOS) & (hour >= _HORA_INICIO) & (hour < _HORA_FIN)

    regimen_ok = ratio_regimen.notna() & (ratio_regimen <= max_ratio_regimen)
    z_valida = z.notna()

    raw_largo = en_ventana_horaria & regimen_ok & z_valida & (z < -umbral_entrada)
    raw_corto = en_ventana_horaria & regimen_ok & z_valida & (z > umbral_entrada)
    raw_entrada = raw_largo | raw_corto

    # Maximo una entrada por dia: solo se permite la primera senal (largo o corto) de cada dia.
    dia = pd.Series(idx.normalize(), index=idx)
    orden_dia = raw_entrada.astype(int).groupby(dia).cumsum()
    permitido = raw_entrada & (orden_dia == 1)

    entradas_largo = (raw_largo & permitido)
    entradas_corto = (raw_corto & permitido)

    n = len(idx)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread (largo A / corto B), -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        zi = z_vals[i]
        zi_valida = not math.isnan(zi)

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barra_entrada = i
            elif entradas_corto_arr[i]:
                posicion = -1
                barra_entrada = i

        elif posicion == 1:
            en_tiempo = (i - barra_entrada) >= horizonte_salida
            cruce = zi_valida and (zi >= 0.0)
            stop = zi_valida and (zi <= -umbral_stop)
            if cruce or stop or en_tiempo:
                salidas_largo_arr[i] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            en_tiempo = (i - barra_entrada) >= horizonte_salida
            cruce = zi_valida and (zi <= 0.0)
            stop = zi_valida and (zi >= umbral_stop)
            if cruce or stop or en_tiempo:
                salidas_corto_arr[i] = True
                posicion = 0
                barra_entrada = -1

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    # Salvaguarda de exclusividad estricta entre entrada-largo y entrada-corto en la misma barra.
    choque = entradas_largo & entradas_corto
    if choque.any():
        entradas_largo = entradas_largo & ~choque
        entradas_corto = entradas_corto & ~choque

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto