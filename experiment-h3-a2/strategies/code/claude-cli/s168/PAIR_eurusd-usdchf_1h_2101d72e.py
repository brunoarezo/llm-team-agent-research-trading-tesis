import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_window": (30, 300, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 150, "int"),
}


def _spread(df_a, df_b, lookback):
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    r1 = log_close_a - log_close_a.shift(lookback)
    r2 = log_close_b - log_close_b.shift(lookback)

    s = r1 + r2
    return r1, r2, s


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    r1, r2, s = _spread(df_a, df_b, lookback)

    media = s.rolling(window=z_window, min_periods=z_window).mean()
    desviacion = s.rolling(window=z_window, min_periods=z_window).std()

    z = (s - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = r1
    out["ret_b"] = r2
    out["spread"] = s
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entry:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                    salidas_largo.iat[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                    salidas_corto.iat[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto