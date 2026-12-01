import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "min_dev": (0.5, 2.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute_ratio_z(df_a, df_b, z_n, min_dev):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    media = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    desv = log_ratio.rolling(window=z_n, min_periods=z_n).std()

    z = (log_ratio - media) / desv.replace(0, np.nan)

    desv_larga = log_ratio.expanding(min_periods=z_n).std()
    dev_abs = (log_ratio - media).abs()
    amplitud_ok = dev_abs > (min_dev * desv_larga)

    return log_ratio, media, desv, z, amplitud_ok


def indicators(df_a, df_b, z_n, z_entry, z_exit, min_dev, hold_max):
    log_ratio, media, desv, z, amplitud_ok = _compute_ratio_z(df_a, df_b, z_n, min_dev)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_movil"] = media
    out["desviacion"] = desv
    out["z_score"] = z
    out["amplitud_ok"] = amplitud_ok
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, min_dev, hold_max):
    log_ratio, media, desv, z, amplitud_ok = _compute_ratio_z(df_a, df_b, z_n, min_dev)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    amp_vals = amplitud_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        amp_i = amp_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if amp_i and zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif amp_i and zi > z_entry:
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