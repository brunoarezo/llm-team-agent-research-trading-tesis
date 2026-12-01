import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desv_segura = desv.where(desv > 0, np.nan)
    z = (spread - media) / desv_segura

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z_vals = ind["z"].to_numpy()
    idx = df_a.index
    n = len(idx)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    position = 0
    bars_in_pos = 0
    z_prev = np.nan

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            z_prev = zi
            continue

        if position == 0:
            if not np.isnan(z_prev):
                if zi < -z_entrada and z_prev >= -z_entrada:
                    entradas_largo[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entrada and z_prev <= z_entrada:
                    entradas_corto[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) <= z_salida or bars_in_pos >= hold_max:
                    salidas_largo[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) <= z_salida or bars_in_pos >= hold_max:
                    salidas_corto[i] = True
                    position = 0
                    bars_in_pos = 0

        z_prev = zi

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )