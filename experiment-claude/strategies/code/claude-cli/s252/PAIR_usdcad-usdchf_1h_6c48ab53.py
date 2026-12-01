import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.0, 1.0, "float"),
    "cooldown": (1, 20, "int"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, cooldown, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, cooldown, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, cooldown, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    barras_en_pos = 0
    barras_desde_senal = cooldown  # permite entrar desde el inicio si hay datos

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            barras_desde_senal += 1
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            barras_desde_senal += 1
            puede_entrar = barras_desde_senal >= cooldown

            if puede_entrar and zv <= -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
                barras_desde_senal = 0
            elif puede_entrar and zv >= umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
                barras_desde_senal = 0
        else:
            barras_en_pos += 1
            salir = abs(zv) <= umbral_z_salida or barras_en_pos >= hold_max

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
                barras_desde_senal = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto