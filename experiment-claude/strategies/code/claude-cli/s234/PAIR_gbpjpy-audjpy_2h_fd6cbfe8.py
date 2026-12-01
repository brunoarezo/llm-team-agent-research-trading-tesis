import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
    "vol_lookback_mult": (2, 8, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_lookback_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / desv

    vol_window = int(ventana * vol_lookback_mult)
    desv_mediana = desv.rolling(window=vol_window, min_periods=vol_window).median()
    filtro_vol = desv > desv_mediana

    out = pd.DataFrame(index=r.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_vol"] = filtro_vol

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_lookback_mult):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_lookback_mult)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"].fillna(False)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]
        fv = filtro_vals[i]

        if np.isnan(zv):
            continue

        if posicion == 0:
            if fv and zv <= -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif fv and zv >= umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zv) <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zv) <= umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto