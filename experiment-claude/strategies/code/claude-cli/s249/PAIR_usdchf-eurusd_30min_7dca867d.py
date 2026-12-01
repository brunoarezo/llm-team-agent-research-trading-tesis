import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "ret_window": (2, 20, "int"),
    "hold_max": (5, 100, "int"),
}


def _spread(df_a, df_b, ret_window):
    # df_a = usdchf, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # retornos acumulados en ventana corta (no niveles, evita anclaje a
    # una media no estacionaria)
    ret_a = log_a - log_a.shift(ret_window)
    ret_b = log_b - log_b.shift(ret_window)

    # suma porque el dólar entra con signo opuesto en cada cruce:
    # usdchf sube cuando el dólar sube, eurusd sube cuando el dólar baja
    s = ret_a + ret_b
    return s


def indicators(df_a, df_b, ventana, z_in, z_out, ret_window, hold_max):
    s = _spread(df_a, df_b, ret_window)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    std = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, ret_window, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, ret_window, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    valid = z.notna()

    # Señales crudas de entrada: barra cerrada, cruce hacia dentro de la
    # zona extrema (evita reentradas continuas mientras el z-score
    # permanece por fuera del umbral)
    z_vals = z.values
    idx = z.index

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid.iloc[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if zi < -z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < z_out or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < z_out or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto