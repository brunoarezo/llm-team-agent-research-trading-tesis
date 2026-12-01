import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_n": (5, 60, "int"),
    "salida_z": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_n, salida_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    ret_spread = spread.diff()
    vol_real = ret_spread.rolling(window=vol_n, min_periods=vol_n).std(ddof=0)
    vol_mediana = vol_real.rolling(window=200, min_periods=200).median()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["vol_alta"] = vol_real > vol_mediana

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_n, salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_n, salida_z, hold_max)
    z = ind["z"]
    vol_alta = ind["vol_alta"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_alta.to_numpy()

    entra_largo = np.zeros(n, dtype=bool)
    sale_largo = np.zeros(n, dtype=bool)
    entra_corto = np.zeros(n, dtype=bool)
    sale_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if vi and zi < -umbral_z:
                entra_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > umbral_z:
                entra_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < salida_z or barras_en_pos >= hold_max:
                sale_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < salida_z or barras_en_pos >= hold_max:
                sale_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = entra_largo
    salidas_largo[:] = sale_largo
    entradas_corto[:] = entra_corto
    salidas_corto[:] = sale_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto