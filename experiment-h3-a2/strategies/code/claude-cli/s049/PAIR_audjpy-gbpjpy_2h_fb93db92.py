import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_cap": (1.5, 4.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_cap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana).mean()
    desv = r.rolling(ventana).std()
    z = (r - media) / desv

    desv_mediana = desv.expanding(min_periods=ventana).median()
    vol_ratio = desv / desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_cap, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_cap, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        if np.isnan(zi):
            continue

        filtro_vol_ok = (not np.isnan(voli)) and (voli <= vol_cap)

        if posicion == 0:
            if filtro_vol_ok and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif filtro_vol_ok and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto