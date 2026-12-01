import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "vol_floor_mult": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, hold_max, vol_floor_mult):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desviacion
    vol_mediana = desviacion.rolling(window=ventana, min_periods=ventana).median()
    vol_ok = desviacion > (vol_mediana * vol_floor_mult)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_ok"] = vol_ok.astype(float)
    out["umbral_z"] = umbral_z
    out["z_exit"] = z_exit
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, hold_max, vol_floor_mult):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, hold_max, vol_floor_mult)
    idx = ind.index
    z = ind["z"]
    vol_ok = ind["vol_ok"] > 0.5

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0
    barras_en_posicion = 0

    for fecha in idx:
        zi = z.loc[fecha]
        vi = vol_ok.loc[fecha]

        if pd.isna(zi):
            continue

        if posicion == 0:
            if vi and zi < -umbral_z:
                entradas_largo.loc[fecha] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_z:
                entradas_corto.loc[fecha] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                salidas_largo.loc[fecha] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                salidas_corto.loc[fecha] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto