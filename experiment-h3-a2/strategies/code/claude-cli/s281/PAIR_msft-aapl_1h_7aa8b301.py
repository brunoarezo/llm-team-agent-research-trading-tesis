import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, n_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=n_lookback, min_periods=n_lookback).mean()
    desv = spread.rolling(window=n_lookback, min_periods=n_lookback).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def _es_primera_barra_sesion(index):
    # Detecta el primer timestamp de cada día calendario dentro del índice:
    # se usa como proxy de "primera barra de la sesión regular" para
    # excluir el gap de apertura, sin usar información futura.
    dias = pd.Series(index.date, index=index)
    es_primera = dias != dias.shift(1)
    es_primera.iloc[0] = True
    return es_primera


def indicators(df_a, df_b, n_lookback, z_entrada, z_salida, hold_max):
    spread, media, desv, z = _spread_zscore(df_a, df_b, n_lookback)
    primera_barra = _es_primera_barra_sesion(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["primera_barra_sesion"] = primera_barra
    return out


def generate_signals(df_a, df_b, n_lookback, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_lookback, z_entrada, z_salida, hold_max)
    z = ind["z"]
    primera_barra = ind["primera_barra_sesion"]
    valido = z.notna()

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values
    primera_vals = primera_barra.values
    n = len(df_a.index)

    for i in range(n):
        zi = z_vals[i]
        es_valido = valido_vals[i]
        es_primera = primera_vals[i]

        if posicion == 0:
            if es_valido and not es_primera:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if (es_valido and zi > -z_salida) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (es_valido and zi < z_salida) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto