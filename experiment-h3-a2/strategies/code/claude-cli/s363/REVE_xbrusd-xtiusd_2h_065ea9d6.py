import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (8, 28, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv

    vol_n = ventana * 10
    desv_mediana = desv.rolling(window=vol_n, min_periods=vol_n).median()
    desv_suficiente = desv >= desv_mediana

    out = pd.DataFrame(index=idx)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["desv_suficiente"] = desv_suficiente

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)

    z = ind["z"]
    desv_ok = ind["desv_suficiente"].fillna(False)
    valido = z.notna() & desv_ok

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    z_vals = z.values
    valido_vals = valido.values

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = valido_vals[i]

        if estado == 0:
            if ok and zi <= -umbral_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif ok and zi >= umbral_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if math.isnan(zi):
                salir = False
            else:
                salir = (abs(zi) <= umbral_salida) or (zi <= -umbral_stop)
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if math.isnan(zi):
                salir = False
            else:
                salir = (abs(zi) <= umbral_salida) or (zi >= umbral_stop)
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto