import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entry": (1.0, 3.0, "float"),
    "umbral_z_exit": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "vol_floor": (0.3, 1.5, "float"),
}


def _zscore(df_a, df_b, ventana):
    r = np.log(df_a["close"]) - np.log(df_b["close"])
    media = r.rolling(ventana).mean()
    desv = r.rolling(ventana).std()
    z = (r - media) / desv
    return r, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z_entry, umbral_z_exit, hold_max, vol_floor):
    r, media, desv, z = _zscore(df_a, df_b, ventana)
    desv_mediana = desv.rolling(200, min_periods=1).median()
    piso_vol = vol_floor * desv_mediana
    vol_ok = desv > piso_vol

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media_movil"] = media
    out["desviacion_movil"] = desv
    out["z"] = z
    out["desv_mediana_200"] = desv_mediana
    out["piso_vol"] = piso_vol
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entry, umbral_z_exit, hold_max, vol_floor):
    ind = indicators(df_a, df_b, ventana, umbral_z_entry, umbral_z_exit, hold_max, vol_floor)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -umbral_z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > umbral_z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -umbral_z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= umbral_z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto