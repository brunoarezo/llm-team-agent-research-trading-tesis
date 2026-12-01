import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (6, 72, "int"),
}


def _logratio_zscore(df_a, df_b, ventana_z):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (log_ratio - media) / desv

    ventana_min = ventana_z * 3
    desv_min = desv.rolling(window=ventana_min, min_periods=ventana_min).min()

    return log_ratio, media, desv, z, desv_min


def indicators(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    log_ratio, media, desv, z, desv_min = _logratio_zscore(df_a, df_b, ventana_z)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media_log_ratio"] = media
    out["desv_log_ratio"] = desv
    out["z"] = z
    out["desv_min_ventana"] = desv_min
    out["desv_comprimida"] = desv <= desv_min
    return out


def generate_signals(df_a, df_b, ventana_z, z_entrada, z_salida, hold_max):
    log_ratio, media, desv, z, desv_min = _logratio_zscore(df_a, df_b, ventana_z)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    desv_vals = desv.values
    desv_min_vals = desv_min.values

    desv_no_comprimida = np.zeros(n, dtype=bool)
    valid = ~np.isnan(desv_vals) & ~np.isnan(desv_min_vals)
    desv_no_comprimida[valid] = desv_vals[valid] > desv_min_vals[valid]

    valid_z = ~np.isnan(z_vals)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_z[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if desv_no_comprimida[i]:
                if zi < -z_entrada:
                    posicion = 1
                    barras_en_pos = 0
                    ent_largo[i] = True
                elif zi > z_entrada:
                    posicion = -1
                    barras_en_pos = 0
                    ent_corto[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                posicion = 0
                sal_largo[i] = True
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                posicion = 0
                sal_corto[i] = True

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto