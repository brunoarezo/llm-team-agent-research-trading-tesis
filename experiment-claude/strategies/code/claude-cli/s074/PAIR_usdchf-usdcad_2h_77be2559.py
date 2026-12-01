import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "vol_min": (5, 60, "int"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, vol_min, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    desviacion = spread.rolling(window=n_z, min_periods=n_z).std()

    zscore = (spread - media) / desviacion

    # Percentil móvil de la desviación típica sobre las últimas 500 barras
    # (usa solo información pasada: rolling estándar, no centrado)
    vol_percentil = desviacion.rolling(window=500, min_periods=n_z).apply(
        lambda x: (x < x[-1]).mean() * 100.0, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["vol_percentil"] = vol_percentil
    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, vol_min, hold_max):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, vol_min, hold_max)
    zscore = ind["zscore"]
    vol_percentil = ind["vol_percentil"]

    vol_ok = vol_percentil > vol_min

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = zscore.to_numpy()
    vol_vals = vol_ok.to_numpy()
    n = len(z_vals)

    largo_arr = np.zeros(n, dtype=bool)
    salida_largo_arr = np.zeros(n, dtype=bool)
    corto_arr = np.zeros(n, dtype=bool)
    salida_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]
        v = vol_vals[i]

        if np.isnan(z):
            continue

        if en_largo:
            barras_en_pos += 1
            if z >= -z_salida or barras_en_pos >= hold_max:
                salida_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if z <= z_salida or barras_en_pos >= hold_max:
                salida_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if bool(v) and z < -z_entrada:
                largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif bool(v) and z > z_entrada:
                corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salida_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(corto_arr, index=df_a.index)
    salidas_corto = pd.Series(salida_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto