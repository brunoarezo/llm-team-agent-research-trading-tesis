import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_larga": (60, 400, "int"),
    "k_banda": (1.5, 4.0, "float"),
    "k_salida": (0.1, 1.2, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, n_larga, k_banda, k_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    media_a = close_a.rolling(n_larga).mean()
    media_b = close_b.rolling(n_larga).mean()

    norm_a = close_a / media_a
    norm_b = close_b / media_b

    spread = norm_a - norm_b
    spread_media = spread.rolling(n_larga).mean()
    spread_std = spread.rolling(n_larga).std()

    zscore = (spread - spread_media) / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_media"] = spread_media
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_larga, k_banda, k_salida, hold_max):
    ind = indicators(df_a, df_b, n_larga, k_banda, k_salida, hold_max)
    z = ind["zscore"].shift(1)

    barato = z < -k_banda
    caro = z > k_banda
    dentro_banda = z.abs() < k_salida

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values
    dentro_vals = dentro_banda.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if posicion == 0:
            if barato_vals[i]:
                posicion = 1
                barras_en_posicion = 0
                ent_l[i] = True
            elif caro_vals[i]:
                posicion = -1
                barras_en_posicion = 0
                ent_c[i] = True
        elif posicion == 1:
            barras_en_posicion += 1
            if dentro_vals[i] or barras_en_posicion >= hold_max:
                posicion = 0
                barras_en_posicion = 0
                sal_l[i] = True
        elif posicion == -1:
            barras_en_posicion += 1
            if dentro_vals[i] or barras_en_posicion >= hold_max:
                posicion = 0
                barras_en_posicion = 0
                sal_c[i] = True

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto