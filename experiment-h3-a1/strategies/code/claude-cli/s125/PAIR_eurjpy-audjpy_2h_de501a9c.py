import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "vol_n": (5, 40, "int"),
    "hold_max": (10, 120, "int"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_n, hold_max):
    ratio = _log_ratio(df_a, df_b)

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (ratio - media) / desv

    ret_ratio = ratio.diff()
    vol_actual = ret_ratio.rolling(window=vol_n, min_periods=vol_n).std()
    vol_mediana = vol_actual.rolling(window=ventana, min_periods=ventana).median()
    expansion = vol_actual > vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["expansion"] = expansion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_n, hold_max)
    zscore = ind["zscore"]
    expansion = ind["expansion"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = zscore.to_numpy()
    exp_vals = expansion.to_numpy()
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        z = z_vals[i]
        exp = bool(exp_vals[i])

        if posicion == 0:
            if z <= -umbral_z and exp:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z >= umbral_z and exp:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if z >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if z <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto