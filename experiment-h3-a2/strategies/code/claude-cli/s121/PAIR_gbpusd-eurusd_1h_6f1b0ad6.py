import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "look_n": (5, 60, "int"),
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, look_n, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    # Diferencial de retornos acumulados sobre ventana corta (estacionario por construccion)
    cum_ret_a = log_ret_a.rolling(window=look_n, min_periods=look_n).sum()
    cum_ret_b = log_ret_b.rolling(window=look_n, min_periods=look_n).sum()

    spread = cum_ret_a - cum_ret_b

    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    sigma = spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)

    z = (spread - media) / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ret_a"] = log_ret_a
    out["log_ret_b"] = log_ret_b
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["z_in"] = z_in
    out["z_out"] = z_out
    return out


def generate_signals(df_a, df_b, look_n, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, look_n, z_n, z_in, z_out, hold_max)
    z = ind["z"]
    n = len(z)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            # Sin dato valido: si estamos en posicion, mantenemos el conteo
            # pero no podemos evaluar salida por z; solo por hold_max.
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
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