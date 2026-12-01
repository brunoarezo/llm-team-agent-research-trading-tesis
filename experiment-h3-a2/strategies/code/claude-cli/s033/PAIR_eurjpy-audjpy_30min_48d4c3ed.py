import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.05, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "ventana_vol": (50, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    # Media y desviación sobre n_z barras CERRADAS, sin incluir la barra actual.
    media = spread.rolling(ventana).mean().shift(1)
    desviacion = spread.rolling(ventana).std().shift(1)

    zscore = (spread - media) / desviacion

    # Filtro de régimen: la desviación móvil debe superar su propia mediana
    # de ventana_vol barras, para evitar operar cuando el residuo está
    # demasiado comprimido para cubrir costes.
    vol_mediana = desviacion.rolling(ventana_vol).median()
    vol_filtro = desviacion > vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["vol_mediana"] = vol_mediana
    out["vol_filtro"] = vol_filtro
    out["umbral_entrada_pos"] = umbral_z
    out["umbral_entrada_neg"] = -umbral_z
    out["umbral_salida_pos"] = umbral_salida
    out["umbral_salida_neg"] = -umbral_salida
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_vol):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_vol)

    z = ind["zscore"].to_numpy()
    vol_ok = ind["vol_filtro"].fillna(False).to_numpy()

    n = len(df_a.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if vol_ok[i] and zi < -umbral_z:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif vol_ok[i] and zi > umbral_z:
                entradas_corto[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if zi >= -umbral_salida or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if zi <= umbral_salida or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )