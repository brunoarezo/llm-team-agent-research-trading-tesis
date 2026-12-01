import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ancla_n": (100, 800, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _zscore(spread, ancla_n):
    media = spread.rolling(ancla_n, min_periods=ancla_n).mean()
    desv = spread.rolling(ancla_n, min_periods=ancla_n).std(ddof=0)
    z = (spread - media) / desv.replace(0, np.nan)
    return media, desv, z


def indicators(df_a, df_b, ventana, ancla_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    # suavizado corto opcional del spread (solo pasado, no centrado)
    spread_suave = spread.rolling(ventana, min_periods=ventana).mean()

    media_ancla, desv_ancla, z = _zscore(spread_suave, ancla_n)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_suave"] = spread_suave
    out["media_ancla"] = media_ancla
    out["desv_ancla"] = desv_ancla
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, ancla_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, ancla_n, z_in, z_out, hold_max)
    z = ind["zscore"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto