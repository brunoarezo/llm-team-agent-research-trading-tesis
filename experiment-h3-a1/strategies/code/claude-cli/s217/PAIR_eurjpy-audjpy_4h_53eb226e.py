import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "ventana_corta": (5, 40, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def _ratio_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = log_a - log_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media) / desv
    return ratio, media, desv, z


def indicators(df_a, df_b, ventana, ventana_corta, umbral_z, umbral_z_salida, hold_max):
    ratio, media, desv, z = _ratio_zscore(df_a, df_b, ventana)

    vol_corta = ratio.rolling(window=ventana_corta, min_periods=ventana_corta).std()
    vol_mediana = vol_corta.rolling(window=250, min_periods=250).median()
    vol_ratio = vol_corta / vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, ventana, ventana_corta, umbral_z, umbral_z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_corta, umbral_z, umbral_z_salida, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    valido = z.notna() & vol_ratio.notna()

    filtro_vol_cap = 2.0
    filtro_estructural = vol_ratio <= filtro_vol_cap

    cond_barato = valido & filtro_estructural & (z <= -umbral_z)
    cond_caro = valido & filtro_estructural & (z >= umbral_z)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    barato_vals = cond_barato.values
    caro_vals = cond_caro.values
    valido_vals = valido.values

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            continue

        if posicion == 0:
            if barato_vals[i]:
                posicion = 1
                barras_en_posicion = 0
                ent_l[i] = True
            elif caro_vals[i]:
                posicion = -1
                barras_en_posicion = 0
                ent_c[i] = True
        elif posicion == 1:
            barras_en_posicion += 1
            zi = z_vals[i]
            if (not np.isnan(zi) and zi >= -umbral_z_salida) or barras_en_posicion >= hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            zi = z_vals[i]
            if (not np.isnan(zi) and zi <= umbral_z_salida) or barras_en_posicion >= hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_l, index=df_a.index)
    salidas_largo = pd.Series(sal_l, index=df_a.index)
    entradas_corto = pd.Series(ent_c, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto