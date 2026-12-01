import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv

    return pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "zscore": zscore,
        },
        index=df_a.index,
    )


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_in:
                posicion = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif zi > z_in:
                posicion = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_pos += 1
            revirtio = abs(zi) < z_out
            agoto_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (revirtio or agoto_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (revirtio or agoto_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto