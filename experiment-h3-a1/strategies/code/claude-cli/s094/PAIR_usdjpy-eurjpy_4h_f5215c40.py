import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore(close, ventana):
    log_price = np.log(close)
    media = log_price.rolling(ventana, min_periods=ventana).mean()
    desv = log_price.rolling(ventana, min_periods=ventana).std(ddof=0)
    return (log_price - media) / desv


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    z_a = _zscore(df_a["close"], ventana)
    z_b = _zscore(df_b["close"], ventana)

    z_spread = z_a - z_b
    media_spread = z_spread.rolling(ventana, min_periods=ventana).mean()
    desv_spread = z_spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z_spread_norm = (z_spread - media_spread) / desv_spread

    out = pd.DataFrame(index=df_a.index)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["z_spread"] = z_spread
    out["media_spread"] = media_spread
    out["desv_spread"] = desv_spread
    out["z_spread_norm"] = z_spread_norm
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z_spread"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi <= -entry_z:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= entry_z:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -exit_z or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= exit_z or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto