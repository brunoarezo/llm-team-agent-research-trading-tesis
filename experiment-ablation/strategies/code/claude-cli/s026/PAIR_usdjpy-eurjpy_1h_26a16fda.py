import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "max_horas": (4, 48, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_horas):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    hora = pd.Series(spread.index.hour, index=spread.index)
    ventana_asia = (hora >= 0) & (hora < 3)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["ventana_asia"] = ventana_asia
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_horas):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, max_horas)
    z = ind["z"]
    ventana_asia = ind["ventana_asia"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    asia_vals = ventana_asia.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        asia_i = asia_vals[i]

        if np.isnan(zi):
            barras_en_posicion += 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if asia_i and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif asia_i and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or zi < -z_stop or barras_en_posicion >= max_horas:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or zi > z_stop or barras_en_posicion >= max_horas:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto