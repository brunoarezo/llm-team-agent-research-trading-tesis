import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_vol": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (3, 40, "int"),
}


def _preparar(df_a, df_b, ventana, ventana_vol):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    ret_acum_a = ret_a.rolling(ventana).sum()
    ret_acum_b = ret_b.rolling(ventana).sum()

    dif = (ret_acum_a - ret_acum_b).shift(1)
    sigma = dif.rolling(ventana_vol).std()
    z = dif / sigma

    dia = pd.Series(idx, index=idx).map(lambda x: x.date())
    primera_barra_dia = dia != dia.shift(1)
    ultima_barra_dia = dia != dia.shift(-1)

    out = pd.DataFrame(index=idx)
    out["ret_acum_a"] = ret_acum_a
    out["ret_acum_b"] = ret_acum_b
    out["dif"] = dif
    out["sigma"] = sigma
    out["z"] = z
    out["dia"] = dia
    out["primera_barra_dia"] = primera_barra_dia
    out["ultima_barra_dia"] = ultima_barra_dia
    return out


def indicators(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, hold_max):
    out = _preparar(df_a, df_b, ventana, ventana_vol)
    return out[["ret_acum_a", "ret_acum_b", "dif", "sigma", "z"]]


def generate_signals(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, hold_max):
    out = _preparar(df_a, df_b, ventana, ventana_vol)
    z = out["z"]
    primera_barra_dia = out["primera_barra_dia"]
    ultima_barra_dia = out["ultima_barra_dia"]
    n = len(out)

    entradas_largo = pd.Series(False, index=out.index)
    salidas_largo = pd.Series(False, index=out.index)
    entradas_corto = pd.Series(False, index=out.index)
    salidas_corto = pd.Series(False, index=out.index)

    z_vals = z.values
    primera_vals = primera_barra_dia.values
    ultima_vals = ultima_barra_dia.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not (math.isnan(zi) if zi is not None else True)

        if posicion == 0:
            if valido and not primera_vals[i]:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            forzar_cierre = bool(ultima_vals[i])
            cruzo_salida = False
            if valido:
                if posicion == 1 and zi >= -umbral_salida:
                    cruzo_salida = True
                elif posicion == -1 and zi <= umbral_salida:
                    cruzo_salida = True

            tiempo_agotado = barras_en_pos >= hold_max

            if forzar_cierre or cruzo_salida or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto