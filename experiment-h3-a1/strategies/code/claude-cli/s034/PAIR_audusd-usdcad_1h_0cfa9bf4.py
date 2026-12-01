import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (400, 900, "int"),
    "k_entrada": (1.5, 2.5, "float"),
    "k_salida": (0.2, 1.2, "float"),
    "n_max": (100, 500, "int"),
}


def _spread(df_a, df_b):
    ratio = df_a["close"] / df_b["close"]
    return np.log(ratio)


def indicators(df_a, df_b, n_media, k_entrada, k_salida, n_max):
    log_ratio = _spread(df_a, df_b)

    media = log_ratio.rolling(window=n_media, min_periods=n_media).mean()
    sigma = log_ratio.rolling(window=n_media, min_periods=n_media).std(ddof=0)

    z_score = (log_ratio - media) / sigma

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z_score"] = z_score
    out["banda_entrada_baja"] = media - k_entrada * sigma
    out["banda_entrada_alta"] = media + k_entrada * sigma
    out["banda_salida_baja"] = media - k_salida * sigma
    out["banda_salida_alta"] = media + k_salida * sigma

    return out


def generate_signals(df_a, df_b, n_media, k_entrada, k_salida, n_max):
    ind = indicators(df_a, df_b, n_media, k_entrada, k_salida, n_max)
    z = ind["z_score"]

    valido = z.notna()

    entradas_largo = valido & (z < -k_entrada)
    entradas_corto = valido & (z > k_entrada)

    dentro_banda_salida = valido & (z.abs() < k_salida)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    dentro_banda_arr = dentro_banda_salida.to_numpy()

    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)
    ent_largo_arr = np.zeros(n, dtype=bool)
    ent_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if dentro_banda_arr[i] or barras_en_pos >= n_max:
                sal_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if dentro_banda_arr[i] or barras_en_pos >= n_max:
                sal_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if entradas_largo_arr[i]:
                ent_largo_arr[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                ent_corto_arr[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(ent_largo_arr, index=idx)
    salidas_largo_final = pd.Series(sal_largo_arr, index=idx)
    entradas_corto_final = pd.Series(ent_corto_arr, index=idx)
    salidas_corto_final = pd.Series(sal_corto_arr, index=idx)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )