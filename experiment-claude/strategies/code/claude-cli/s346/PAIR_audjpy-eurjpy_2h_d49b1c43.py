import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (5, 40, "int"),
    "n_larga": (60, 250, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 0.5, "float"),
    "hold_max": (10, 80, "int"),
}


def _residuo(df_a, df_b, n_corta, n_larga):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media_corta = s.rolling(window=n_corta, min_periods=n_corta).mean()
    media_larga = s.rolling(window=n_larga, min_periods=n_larga).mean()
    r = (s - media_corta) - (media_corta - media_larga)
    sigma_r = r.rolling(window=n_larga, min_periods=n_larga).std()
    return s, media_corta, media_larga, r, sigma_r


def indicators(df_a, df_b, n_corta, n_larga, umbral_z, umbral_salida, hold_max):
    s, media_corta, media_larga, r, sigma_r = _residuo(df_a, df_b, n_corta, n_larga)
    z = r / sigma_r.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media_corta"] = media_corta
    out["media_larga"] = media_larga
    out["residuo"] = r
    out["sigma_r"] = sigma_r
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_corta, n_larga, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, n_corta, n_larga, umbral_z, umbral_salida, hold_max)
    r = ind["residuo"]
    z = ind["z"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    r_vals = r.values
    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ri = r_vals[i]
        ri_prev = r_vals[i - 1] if i > 0 else np.nan

        if np.isnan(zi) or np.isnan(ri):
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_al_alza = (not np.isnan(ri_prev)) and (ri_prev < -umbral_salida) and (ri >= -umbral_salida)
            cruce_a_la_baja = (not np.isnan(ri_prev)) and (ri_prev > umbral_salida) and (ri <= umbral_salida)

            if posicion == 1:
                if cruce_al_alza or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if cruce_a_la_baja or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto