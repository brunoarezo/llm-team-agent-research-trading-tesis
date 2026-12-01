import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "atr_cap": (1.2, 4.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _true_range_ratio(ratio):
    prev = ratio.shift(1)
    return (ratio - prev).abs()


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, atr_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) + np.log(close_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    tr = _true_range_ratio(r)
    atr20 = tr.rolling(window=20, min_periods=20).mean()
    atr_mediana250 = atr20.rolling(window=250, min_periods=250).median()
    filtro_dislocacion = atr20 <= (atr_cap * atr_mediana250)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr20"] = atr20
    out["atr_mediana250"] = atr_mediana250
    out["filtro_dislocacion"] = filtro_dislocacion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, atr_cap, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, atr_cap, hold_max)
    z = ind["z"]
    filtro = ind["filtro_dislocacion"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    filtro_vals = filtro.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if math.isnan(zi):
            continue

        if posicion == 0:
            if fi:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max or abs(zi) > 4.0:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max or abs(zi) > 4.0:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto