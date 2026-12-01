import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "vol_max": (1.2, 3.0, "float"),
}


def _residuo_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    sigma = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / sigma
    return r, media, sigma, z


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, vol_max):
    r, media, sigma, z = _residuo_z(df_a, df_b, ventana)
    sigma_mediana_250 = sigma.rolling(window=250, min_periods=250).median()
    ratio_vol = sigma / sigma_mediana_250

    out = pd.DataFrame(index=df_a.index)
    out["residuo"] = r
    out["media_residuo"] = media
    out["sigma_residuo"] = sigma
    out["z"] = z
    out["sigma_mediana_250"] = sigma_mediana_250
    out["ratio_vol"] = ratio_vol
    out["umbral_z"] = umbral_z
    out["z_salida"] = z_salida
    out["vol_max"] = vol_max
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, vol_max):
    r, media, sigma, z = _residuo_z(df_a, df_b, ventana)
    sigma_mediana_250 = sigma.rolling(window=250, min_periods=250).median()
    ratio_vol = sigma / sigma_mediana_250

    z_prev = z.shift(1)

    filtro_estructural = ratio_vol < vol_max
    filtro_valido = filtro_estructural.fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()
    filtro_vals = filtro_valido.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zt = z_vals[i]
        zt_1 = z_prev_vals[i]
        valido = filtro_vals[i]

        if np.isnan(zt) or np.isnan(zt_1):
            continue

        if en_largo:
            barras_en_pos += 1
            if abs(zt) <= z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if abs(zt) <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if not valido:
            continue

        spread_barato = (zt <= -umbral_z) and (zt_1 > -umbral_z)
        spread_caro = (zt >= umbral_z) and (zt_1 < umbral_z)

        if spread_barato and not spread_caro:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif spread_caro and not spread_barato:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto