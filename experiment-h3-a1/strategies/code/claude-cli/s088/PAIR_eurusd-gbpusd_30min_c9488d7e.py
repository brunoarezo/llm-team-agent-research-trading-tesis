import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "hold_max": (10, 96, "int"),
    "ventana_ancla": (50, 400, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_ancla):
    close_a = df_a["close"]
    close_b = df_b["close"]

    u = np.log(close_a) - np.log(close_b)
    media = u.rolling(window=ventana, min_periods=ventana).mean()
    desv = u.rolling(window=ventana, min_periods=ventana).std()
    z = (u - media) / desv

    desv_mediana = desv.rolling(window=ventana_ancla, min_periods=ventana_ancla).median()
    recorrido_ok = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["u"] = u
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["recorrido_ok"] = recorrido_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_ancla):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, ventana_ancla)
    z = ind["z"]
    recorrido_ok = ind["recorrido_ok"].fillna(False)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_valid = z.notna()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.to_numpy()
    valid_vals = z_valid.to_numpy()
    recorrido_vals = recorrido_ok.to_numpy()

    for i in range(n):
        if not valid_vals[i]:
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if recorrido_vals[i]:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    en_largo = True
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    en_corto = True
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto