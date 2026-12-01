import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_pct_min": (0.05, 0.5, "float"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_pct_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) + np.log(close_b)

    media = log_ratio.rolling(window=n_z, min_periods=n_z).mean()
    desv = log_ratio.rolling(window=n_z, min_periods=n_z).std(ddof=0)

    z = (log_ratio - media) / desv

    # Percentil móvil de la desviación típica sobre la misma ventana:
    # filtro de dispersión suficiente, calculado únicamente con datos pasados.
    vol_percentil = desv.rolling(window=n_z, min_periods=n_z).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_percentil"] = vol_percentil
    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_pct_min):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max, vol_pct_min)
    z = ind["z"]
    vol_percentil = ind["vol_percentil"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    dispersion_ok = vol_percentil >= vol_pct_min

    z_vals = z.to_numpy()
    disp_vals = dispersion_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if di and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif di and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto