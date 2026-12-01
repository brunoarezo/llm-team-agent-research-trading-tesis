import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "deriva_max": (0.05, 0.8, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, deriva_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    idx = idx.sort_values()

    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    log_ratio = np.log(close_a) - np.log(close_b)

    media_n = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv_n = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media_n) / desv_n

    media_n_prev = media_n.shift(ventana)
    pendiente = media_n - media_n_prev
    pendiente_norm = pendiente.abs() / desv_n

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media_n"] = media_n
    out["desv_n"] = desv_n
    out["z"] = z
    out["pendiente_norm"] = pendiente_norm

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, deriva_max, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, deriva_max, hold_max)

    z = ind["z"]
    pendiente_norm = ind["pendiente_norm"]

    valid = z.notna() & pendiente_norm.notna()
    deriva_ok = pendiente_norm < deriva_max

    spread_barato = valid & deriva_ok & (z < -z_in)
    spread_caro = valid & deriva_ok & (z > z_in)
    vuelta_banda = valid & (z.abs() < z_out)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = spread_barato.values
    caro_vals = spread_caro.values
    vuelta_vals = vuelta_banda.values
    valid_vals = valid.values

    for i in range(n):
        if posicion == 0:
            if barato_vals[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif caro_vals[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if (valid_vals[i] and vuelta_vals[i]) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (valid_vals[i] and vuelta_vals[i]) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto