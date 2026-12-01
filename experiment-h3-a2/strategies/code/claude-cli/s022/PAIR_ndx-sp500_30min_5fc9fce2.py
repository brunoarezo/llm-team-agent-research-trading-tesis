import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (30, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "hold_max": (5, 150, "int"),
}


def indicators(df_a, df_b, n_media, z_entrada, hold_max):
    # df_a = ndx, df_b = sp500
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media_spread = spread.rolling(window=n_media, min_periods=n_media).mean()
    std_spread = spread.rolling(window=n_media, min_periods=n_media).std()
    z_score = (spread - media_spread) / std_spread

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media_spread,
            "std_spread": std_spread,
            "z_score": z_score,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_media, z_entrada, hold_max):
    ind = indicators(df_a, df_b, n_media, z_entrada, hold_max)
    z = ind["z_score"]
    idx = z.index
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if zi >= 0.0 or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if zi <= 0.0 or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto