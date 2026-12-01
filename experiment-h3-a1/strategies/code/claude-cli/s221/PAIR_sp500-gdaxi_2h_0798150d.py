import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "n_z": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _compute_z(df_a, df_b, ventana, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    r1 = log_a - log_a.shift(ventana)
    r2 = log_b - log_b.shift(ventana)

    d = r1 - r2

    media = d.rolling(window=n_z, min_periods=n_z).mean()
    desv = d.rolling(window=n_z, min_periods=n_z).std()

    z = (d - media) / desv.replace(0, np.nan)

    return r1, r2, d, media, desv, z


def indicators(df_a, df_b, ventana, n_z, umbral_z, hold_max):
    r1, r2, d, media, desv, z = _compute_z(df_a, df_b, ventana, n_z)

    out = pd.DataFrame(index=df_a.index)
    out["r1"] = r1
    out["r2"] = r2
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, n_z, umbral_z, hold_max):
    _, _, _, _, _, z = _compute_z(df_a, df_b, ventana, n_z)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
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
        elif posicion == 1:
            barras_en_pos += 1
            if zi > 0 or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi < 0 or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto