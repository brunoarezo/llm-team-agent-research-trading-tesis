import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "vol_min": (0.0005, 0.02, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_ok"] = desv >= vol_min

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_min, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        if np.isnan(zi) or not voli:
            if position != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if position == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    position = 0
                    barras_en_pos = 0
            continue

        if position == 0:
            if zi < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                barras_en_pos = 0
            elif zi > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_media = abs(zi) <= umbral_z_salida
            tiempo_agotado = barras_en_pos >= hold_max

            if position == 1:
                if cruce_media or tiempo_agotado:
                    salidas_largo.iloc[i] = True
                    position = 0
                    barras_en_pos = 0
            else:
                if cruce_media or tiempo_agotado:
                    salidas_corto.iloc[i] = True
                    position = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto