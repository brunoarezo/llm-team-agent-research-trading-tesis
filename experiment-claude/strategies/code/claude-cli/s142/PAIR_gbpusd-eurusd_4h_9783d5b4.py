import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "tendencia_n": (5, 60, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, tendencia_n, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - media) / desv

    ret_tendencia_a = log_a - log_a.shift(tendencia_n)
    ret_tendencia_b = log_b - log_b.shift(tendencia_n)
    filtro_tendencia = (
        (np.sign(ret_tendencia_a) == np.sign(ret_tendencia_b))
        & (ret_tendencia_a != 0)
        & (ret_tendencia_b != 0)
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "zscore": zscore,
            "retorno_tendencia_a": ret_tendencia_a,
            "retorno_tendencia_b": ret_tendencia_b,
            "filtro_tendencia": filtro_tendencia,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, tendencia_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, tendencia_n, hold_max)
    idx = ind.index

    z_vals = ind["zscore"].values
    filtro_vals = ind["filtro_tendencia"].fillna(False).values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        fi = bool(filtro_vals[i])
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and fi:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = (not fi) or (not valido) or (abs(zi) < umbral_salida_z) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (not fi) or (not valido) or (abs(zi) < umbral_salida_z) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto