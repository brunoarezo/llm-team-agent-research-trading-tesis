import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.2, 1.2, "float"),
    "hold_max": (20, 150, "int"),
    "umbral_stop": (3.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana, min_periods=ventana).mean()
    sd = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / sd

    sd_mediana = sd.rolling(600, min_periods=600).median()
    sd_filtro = sd > sd_mediana

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    out["sd_mediana"] = sd_mediana
    out["sd_filtro"] = sd_filtro
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, umbral_stop)
    z = ind["z"]
    sd_filtro = ind["sd_filtro"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & sd_filtro.notna()

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -umbral_z and sd_filtro.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z and sd_filtro.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max or abs(zi) > umbral_stop:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_salida or barras_en_pos >= hold_max or abs(zi) > umbral_stop:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto