import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "min_disp": (0.5, 1.5, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, min_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / sigma

    disp_mediana = sigma.expanding(min_periods=ventana).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["disp_mediana"] = disp_mediana
    out["dispersion_ok"] = sigma > (min_disp * disp_mediana)
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, min_disp, hold_max)
    zscore = ind["zscore"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = zscore.to_numpy()
    disp_vals = dispersion_ok.to_numpy()

    for i in range(n):
        z = z_vals[i]
        disp = disp_vals[i]

        if np.isnan(z):
            continue

        if posicion == 0:
            if disp and z <= -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif disp and z >= z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if z >= -z_exit or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if z <= z_exit or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto