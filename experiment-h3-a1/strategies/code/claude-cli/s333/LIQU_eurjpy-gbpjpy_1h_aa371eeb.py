import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (6, 72, "int"),
    "hora_fin_tokio": (8, 14, "int"),
}


def _fuera_de_tokio(index, hora_fin_tokio):
    horas = index.hour
    ini = 23
    fin = int(hora_fin_tokio)
    if ini > fin:
        return (horas >= ini) | (horas < fin)
    else:
        return (horas >= ini) & (horas < fin)


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, hora_fin_tokio):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=int(ventana), min_periods=int(ventana)).mean()
    desvio = spread.rolling(window=int(ventana), min_periods=int(ventana)).std()
    z = (spread - media) / desvio.replace(0, np.nan)

    fuera_tokio = pd.Series(_fuera_de_tokio(idx, hora_fin_tokio), index=idx)

    out = pd.DataFrame({
        "spread": spread,
        "media": media,
        "desvio": desvio,
        "z": z,
        "fuera_tokio": fuera_tokio,
    }, index=idx)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, hora_fin_tokio):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, hora_fin_tokio)
    idx = ind.index

    z = ind["z"]
    fuera_tokio = ind["fuera_tokio"]

    z_valid = z.notna()

    cond_barato = (z < -umbral_z_entrada) & fuera_tokio & z_valid
    cond_caro = (z > umbral_z_entrada) & fuera_tokio & z_valid
    cond_salida_z = (z.abs() < umbral_z_salida) & z_valid

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        barato = bool(cond_barato.iloc[i])
        caro = bool(cond_caro.iloc[i])
        salir_por_z = bool(cond_salida_z.iloc[i])

        if posicion == 0:
            if barato and not caro:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro and not barato:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if salir_por_z or barras_en_posicion >= int(hold_max):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if salir_por_z or barras_en_posicion >= int(hold_max):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto