import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "vol_ref": (50, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def _ratio_zscore(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    ratio = np.log(close_a) - np.log(close_b)
    ratio = pd.Series(ratio.to_numpy(copy=True), index=idx, name="ratio")

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    std_safe = std.replace(0.0, np.nan)
    z = (ratio - media) / std_safe

    return idx, ratio, media, std, z


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_ref, hold_max):
    idx, ratio, media, std, z = _ratio_zscore(df_a, df_b, ventana)

    std_mediana = std.rolling(window=vol_ref, min_periods=vol_ref).median()
    vol_viva = std > std_mediana

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["std_ratio"] = std
    out["z"] = z
    out["std_mediana"] = std_mediana
    out["vol_viva"] = vol_viva
    out["umbral_z_entrada"] = umbral_z_entrada
    out["umbral_z_salida"] = umbral_z_salida

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, vol_ref, hold_max):
    idx, ratio, media, std, z = _ratio_zscore(df_a, df_b, ventana)

    std_mediana = std.rolling(window=vol_ref, min_periods=vol_ref).median()
    vol_viva = (std > std_mediana).fillna(False).to_numpy(copy=True)

    z_arr = z.to_numpy(copy=True)
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    valido = ~np.isnan(z_arr)

    cond_entrada_largo = valido & vol_viva & (z_arr < -umbral_z_entrada)
    cond_entrada_corto = valido & vol_viva & (z_arr > umbral_z_entrada)
    cond_salida_por_z = valido & (np.abs(z_arr) < umbral_z_salida)

    posicion = 0  # 0 = plana, 1 = larga de spread, -1 = corta de spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 0:
            if cond_entrada_largo[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_entrada_corto[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if cond_salida_por_z[i] or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if cond_salida_por_z[i] or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto