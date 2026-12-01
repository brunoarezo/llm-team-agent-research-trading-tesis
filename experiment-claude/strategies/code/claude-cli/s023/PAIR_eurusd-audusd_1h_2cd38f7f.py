import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n_media, k, hold_max):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    media = log_ratio.rolling(n_media).mean()
    cambio = log_ratio.diff()
    sigma = cambio.rolling(n_media).std()
    desvio = log_ratio - media
    banda = k * sigma
    z_score = desvio / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["desvio"] = desvio
    out["banda"] = banda
    out["z_score"] = z_score
    return out


def generate_signals(df_a, df_b, n_media, k, hold_max):
    ind = indicators(df_a, df_b, n_media, k, hold_max)
    desvio = ind["desvio"]
    banda = ind["banda"]

    barato = (desvio < -banda).fillna(False)
    caro = (desvio > banda).fillna(False)
    barato_prev = barato.shift(1, fill_value=False)
    caro_prev = caro.shift(1, fill_value=False)

    nuevo_barato = (barato & ~barato_prev).to_numpy()
    nuevo_caro = (caro & ~caro_prev).to_numpy()

    desvio_prev = desvio.shift(1)
    cruce = (
        ((desvio_prev > 0) & (desvio <= 0)) | ((desvio_prev < 0) & (desvio >= 0))
    ).fillna(False).to_numpy()

    n = len(ind)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if nuevo_barato[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif nuevo_caro[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if cruce[i] or barras_en_pos >= hold_max:
                    salidas_largo[i] = True
                    posicion = 0
                    barras_en_pos = 0
            else:
                if cruce[i] or barras_en_pos >= hold_max:
                    salidas_corto[i] = True
                    posicion = 0
                    barras_en_pos = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )