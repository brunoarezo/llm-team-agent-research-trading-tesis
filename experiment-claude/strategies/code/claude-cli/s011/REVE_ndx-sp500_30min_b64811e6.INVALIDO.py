import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "umbral_entrada": (1.5, 3.5, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
}

_CASH_START_MIN = 9 * 60 + 30   # 09:30
_CASH_END_MIN = 16 * 60          # 16:00 (última barra válida empieza a las 15:30)


def _sesion_contado(index):
    minutos = index.hour * 60 + index.minute
    return (minutos >= _CASH_START_MIN) & (minutos <= (_CASH_END_MIN - 30))


def _ultima_barra_contado(index, es_contado):
    fechas = index.normalize()
    idx_contado = index[es_contado]
    if len(idx_contado) == 0:
        return pd.Series(False, index=index)
    fechas_contado = fechas[es_contado]
    ultimos = pd.Series(idx_contado, index=fechas_contado).groupby(level=0).max()
    es_ultima = index.isin(ultimos.values) & es_contado
    return pd.Series(es_ultima, index=index)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    idx = df_a.index
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(idx)
    vol_a = df_a["volume"]
    vol_b = df_b["volume"].reindex(idx)

    es_contado = pd.Series(_sesion_contado(idx), index=idx)
    ultima_barra = _ultima_barra_contado(idx, es_contado.values)

    spread_full = np.log(close_a) - np.log(close_b)
    vol_total_full = vol_a + vol_b

    # Solo se calculan medias/desvíos/medianas sobre la secuencia de barras
    # de CONTADO (se descartan las nocturnas antes de aplicar la ventana),
    # sin usar nunca información posterior a la barra evaluada.
    idx_contado = idx[es_contado.values]
    spread_c = spread_full.loc[idx_contado]
    vol_total_c = vol_total_full.loc[idx_contado]

    media_c = spread_c.rolling(ventana, min_periods=ventana).mean()
    desv_c = spread_c.rolling(ventana, min_periods=ventana).std()
    z_c = (spread_c - media_c) / desv_c
    vol_mediana_c = vol_total_c.rolling(ventana, min_periods=ventana).median()

    out = pd.DataFrame(index=idx)
    out["spread"] = spread_full
    out["es_contado"] = es_contado
    out["ultima_barra_contado"] = ultima_barra
    out["media"] = media_c.reindex(idx)
    out["desv"] = desv_c.reindex(idx)
    out["z"] = z_c.reindex(idx)
    out["vol_total"] = vol_total_full
    out["vol_mediana"] = vol_mediana_c.reindex(idx)
    out["vol_confirma"] = out["vol_total"] > out["vol_mediana"]

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    es_contado = ind["es_contado"].values
    z = ind["z"].values
    vol_ok = ind["vol_confirma"].values
    ultima = ind["ultima_barra_contado"].values

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread

    for i in range(len(idx)):
        if not es_contado[i]:
            continue
        zi = z[i]
        if np.isnan(zi):
            continue
        vi = bool(vol_ok[i]) if not np.isnan(ind["vol_mediana"].values[i]) else False

        barato = zi < -umbral_entrada
        caro = zi > umbral_entrada
        cond_salida = (abs(zi) < umbral_salida) or (abs(zi) > umbral_stop) or bool(ultima[i])

        if estado == 0:
            if barato and vi:
                entradas_largo.iloc[i] = True
                estado = 1
            elif caro and vi:
                entradas_corto.iloc[i] = True
                estado = -1
        elif estado == 1:
            if cond_salida:
                salidas_largo.iloc[i] = True
                estado = 0
        elif estado == -1:
            if cond_salida:
                salidas_corto.iloc[i] = True
                estado = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto