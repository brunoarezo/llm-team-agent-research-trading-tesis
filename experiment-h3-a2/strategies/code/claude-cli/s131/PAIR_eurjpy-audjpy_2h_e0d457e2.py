import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    r = df_a["close"] / df_b["close"]
    media = r.rolling(ventana).mean()
    desv = r.rolling(ventana).std()
    z = (r - media) / desv
    z = z.where(desv > 0)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    r = df_a["close"] / df_b["close"]
    media = r.rolling(ventana).mean()
    desv = r.rolling(ventana).std()
    z = (r - media) / desv
    z = z.where(desv > 0)

    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_cero = False
            zp = z_prev.iloc[i]
            if not np.isnan(zp):
                if posicion == 1 and (zp < 0 <= zi):
                    cruce_cero = True
                elif posicion == -1 and (zp > 0 >= zi):
                    cruce_cero = True

            if cruce_cero or barras_en_pos >= hold_max:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto