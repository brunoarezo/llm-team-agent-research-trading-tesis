import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_mom": (5, 60, "int"),
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread(df_a, df_b, n_mom):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(n_mom)
    ret_b_inv = -(log_b - log_b.shift(n_mom))

    spread = ret_a + ret_b_inv
    return spread


def indicators(df_a, df_b, n_mom, ventana, z_entry, z_exit, hold_max):
    spread = _spread(df_a, df_b, n_mom)

    media = spread.shift(1).rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.shift(1).rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_mom, ventana, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_mom, ventana, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto