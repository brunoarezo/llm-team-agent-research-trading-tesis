import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_lb": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (20, 300, "int"),
}


def _spread_z(df_a, df_b, n_lb):
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_spread.rolling(window=n_lb, min_periods=n_lb).mean()
    desv = log_spread.rolling(window=n_lb, min_periods=n_lb).std()
    z = (log_spread - media) / desv.replace(0, np.nan)
    return log_spread, media, desv, z


def indicators(df_a, df_b, n_lb, z_in, z_out, hold_max):
    log_spread, media, desv, z = _spread_z(df_a, df_b, n_lb)
    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_lb, z_in, z_out, hold_max):
    _, _, _, z = _spread_z(df_a, df_b, n_lb)
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto