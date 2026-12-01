import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),          # nº de barras (dentro de la ventana horaria) para media/desv del spread
    "umbral_entrada": (1.0, 3.0, "float"),  # umbral de z-score para entrar
    "k_retorno": (1, 20, "int"),          # nº de barras del retorno logarítmico usado en el spread
    "hora_apertura": (0.0, 23.5, "float"),  # hora local (en la zona horaria del índice) de apertura del contado EE.UU.
    "horas_previas": (0.5, 8.0, "float"),   # ancho de la ventana previa a la apertura, en horas
}


def _ventana_horaria(idx, hora_apertura, horas_previas):
    """Booleano: True si la barra cae en [hora_apertura - horas_previas, hora_apertura) del día local."""
    hour = idx.hour + idx.minute / 60.0
    hora_ini = (hora_apertura - horas_previas) % 24.0
    if hora_ini < hora_apertura:
        en_ventana = (hour >= hora_ini) & (hour < hora_apertura)
    else:
        # la ventana cruza la medianoche
        en_ventana = (hour >= hora_ini) | (hour < hora_apertura)
    return pd.Series(en_ventana, index=idx)


def _barra_apertura(idx, hora_apertura):
    """Booleano: True para la barra de 30min que contiene la hora de apertura del contado."""
    hour = idx.hour + idx.minute / 60.0
    return pd.Series((hour >= hora_apertura) & (hour < hora_apertura + 0.5), index=idx)


def indicators(df_a, df_b, ventana, umbral_entrada, k_retorno, hora_apertura, horas_previas):
    idx = df_a.index

    ret_a = np.log(df_a["close"]).diff(k_retorno)
    ret_b = np.log(df_b["close"]).diff(k_retorno)
    spread = ret_a - ret_b

    en_ventana = _ventana_horaria(idx, hora_apertura, horas_previas)
    es_apertura = _barra_apertura(idx, hora_apertura)

    # Media y desviación del spread estimadas SOLO sobre barras históricas de la misma
    # ventana horaria (se extrae la subserie de barras dentro de la ventana, se calcula
    # el rolling causal sobre esa subserie, y se reindexa de vuelta al índice completo).
    spread_ventana = spread[en_ventana.values]
    media_ventana = spread_ventana.rolling(ventana, min_periods=ventana).mean()
    desv_ventana = spread_ventana.rolling(ventana, min_periods=ventana).std()
    z_ventana = (spread_ventana - media_ventana) / desv_ventana

    media = media_ventana.reindex(idx)
    desv = desv_ventana.reindex(idx)
    z = z_ventana.reindex(idx)

    df_ind = pd.DataFrame(index=idx)
    df_ind["ret_a"] = ret_a
    df_ind["ret_b"] = ret_b
    df_ind["spread"] = spread
    df_ind["en_ventana"] = en_ventana
    df_ind["es_apertura"] = es_apertura
    df_ind["media_spread"] = media
    df_ind["desv_spread"] = desv
    df_ind["z"] = z

    return df_ind


def generate_signals(df_a, df_b, ventana, umbral_entrada, k_retorno, hora_apertura, horas_previas):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, k_retorno, hora_apertura, horas_previas)

    z = ind["z"]
    en_ventana = ind["en_ventana"].fillna(False)
    es_apertura = ind["es_apertura"].fillna(False)

    z_prev = z.shift(1)

    cruza_al_alza = (z_prev < 0) & (z >= 0)
    cruza_a_la_baja = (z_prev > 0) & (z <= 0)

    entradas_largo = (en_ventana & (z < -umbral_entrada)).fillna(False)
    entradas_corto = (en_ventana & (z > umbral_entrada)).fillna(False)

    salidas_largo = (es_apertura | cruza_al_alza).fillna(False)
    salidas_corto = (es_apertura | cruza_a_la_baja).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto