import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"].astype(float))
    log_b = np.log(df_b["close"].astype(float))
    idx = log_a.index.union(log_b.index)
    log_a = log_a.reindex(idx)
    log_b = log_b.reindex(idx)

    ratio = (log_a - log_b).copy()
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desv_segura = desv.replace(0.0, np.nan)
    z = (ratio - media) / desv_segura
    return ratio, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ratio, media, desv, z = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=z.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desvest"] = desv
    out["z"] = z
    out["entry_z"] = float(entry_z)
    out["exit_z"] = float(exit_z)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    n = len(z)
    z_vals = z.to_numpy(copy=True)
    z_prev = np.empty(n, dtype=float)
    z_prev[:] = np.nan
    z_prev[1:] = z_vals[:-1]

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    valido = ~np.isnan(z_vals) & ~np.isnan(z_prev)

    cruza_abajo = valido & (z_vals < -entry_z) & ~(z_prev < -entry_z)
    cruza_arriba = valido & (z_vals > entry_z) & ~(z_prev > entry_z)

    entradas_largo[cruza_abajo] = True
    entradas_corto[cruza_arriba] = True

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if en_posicion == 1:
            barras_en_pos += 1
            z_i = z_vals[i]
            revertido = (not np.isnan(z_i)) and (abs(z_i) < exit_z)
            expirado = barras_en_pos >= hold_max
            if revertido or expirado:
                salidas_largo[i] = True
                en_posicion = 0
                barras_en_pos = 0
        elif en_posicion == -1:
            barras_en_pos += 1
            z_i = z_vals[i]
            revertido = (not np.isnan(z_i)) and (abs(z_i) < exit_z)
            expirado = barras_en_pos >= hold_max
            if revertido or expirado:
                salidas_corto[i] = True
                en_posicion = 0
                barras_en_pos = 0

        if en_posicion == 0:
            if entradas_largo[i]:
                en_posicion = 1
                barras_en_pos = 0
            elif entradas_corto[i]:
                en_posicion = -1
                barras_en_pos = 0
        else:
            entradas_largo[i] = False
            entradas_corto[i] = False

    entradas_largo_s = pd.Series(entradas_largo, index=z.index)
    salidas_largo_s = pd.Series(salidas_largo, index=z.index)
    entradas_corto_s = pd.Series(entradas_corto, index=z.index)
    salidas_corto_s = pd.Series(salidas_corto, index=z.index)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s