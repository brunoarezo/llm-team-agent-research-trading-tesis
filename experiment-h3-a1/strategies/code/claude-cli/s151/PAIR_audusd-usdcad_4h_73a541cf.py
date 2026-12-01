import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "pendiente_max": (0.01, 0.3, "float"),
    "espera_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, pendiente_max, espera_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)
    media_s = s.rolling(window=ventana, min_periods=ventana).mean()
    desv_s = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media_s) / desv_s

    pendiente_media = media_s.diff()
    pendiente_z = pendiente_media / desv_s

    filtro_ok = (pendiente_z.abs() < pendiente_max).astype(float)

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["media_s"] = media_s
    out["desv_s"] = desv_s
    out["z"] = z
    out["pendiente_z"] = pendiente_z
    out["filtro_ok"] = filtro_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, pendiente_max, espera_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, pendiente_max, espera_max)

    z = ind["z"]
    filtro_ok = ind["filtro_ok"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0
    barras_en_posicion = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        fi = filtro_ok.iloc[i]

        if pd.isna(zi) or pd.isna(fi):
            continue

        filtro_pasa = fi > 0.5

        if posicion == 0:
            if filtro_pasa and zi < -umbral_entrada:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif filtro_pasa and zi > umbral_entrada:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_posicion += 1
            debe_salir = (abs(zi) < umbral_salida) or (barras_en_posicion >= espera_max)

            if posicion == 1 and debe_salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and debe_salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto