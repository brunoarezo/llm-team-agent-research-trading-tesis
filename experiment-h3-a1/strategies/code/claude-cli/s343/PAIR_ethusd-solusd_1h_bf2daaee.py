import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "umbral_salida": (0.1, 0.8, "float"),
    "hold_max": (18, 48, "int"),
}


def _zscore_and_vol(df_a, df_b, ventana, n_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b

    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desv.replace(0, np.nan)

    ret_r = r.diff()
    vol_rel = ret_r.rolling(n_vol, min_periods=n_vol).std()
    vol_mediana = vol_rel.rolling(ventana, min_periods=ventana).median()

    return r, media, desv, z, vol_rel, vol_mediana


def indicators(df_a, df_b, ventana, umbral_z, n_vol, umbral_salida, hold_max):
    r, media, desv, z, vol_rel, vol_mediana = _zscore_and_vol(
        df_a, df_b, ventana, n_vol
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media_ratio"] = media
    out["desv_ratio"] = desv
    out["zscore"] = z
    out["vol_relativa"] = vol_rel
    out["vol_mediana"] = vol_mediana
    out["expansion_vol"] = vol_rel > vol_mediana
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, n_vol, umbral_salida, hold_max):
    r, media, desv, z, vol_rel, vol_mediana = _zscore_and_vol(
        df_a, df_b, ventana, n_vol
    )

    valido = z.notna() & vol_rel.notna() & vol_mediana.notna()
    expansion = (vol_rel > vol_mediana) & valido

    spread_barato = (z < -umbral_z) & expansion
    spread_caro = (z > umbral_z) & expansion

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = spread_barato.values
    caro_vals = spread_caro.values
    valido_vals = valido.values

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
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