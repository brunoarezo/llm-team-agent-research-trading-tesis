import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv
    ret_a = close_a.pct_change()

    out = pd.DataFrame(index=idx)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["r"] = r
    out["media_r"] = media
    out["desv_r"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    return out


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    return _spread_zscore(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max):
    data = _spread_zscore(df_a, df_b, ventana)
    z = data["z"]
    ret_a = data["ret_a"]
    n = len(data)

    entradas_largo = pd.Series(False, index=data.index)
    salidas_largo = pd.Series(False, index=data.index)
    entradas_corto = pd.Series(False, index=data.index)
    salidas_corto = pd.Series(False, index=data.index)

    z_vals = z.values
    ret_vals = ret_a.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ri = ret_vals[i]

        if np.isnan(zi) or np.isnan(ri):
            continue

        if posicion == 0:
            if zi <= -umbral_z_entrada and ri < 0:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_z_entrada and ri > 0:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto