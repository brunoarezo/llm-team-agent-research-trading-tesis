import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),
    "k_ent": (1.0, 3.5, "float"),
    "k_sal": (0.1, 1.5, "float"),
    "hold_max": (5, 90, "int"),
}


def indicators(df_a, df_b, n_ma, k_ent, k_sal, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b

    media = s.rolling(window=n_ma, min_periods=n_ma).mean()
    desv = s.rolling(window=n_ma, min_periods=n_ma).std()

    z = (s - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ma, k_ent, k_sal, hold_max):
    ind = indicators(df_a, df_b, n_ma, k_ent, k_sal, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    valid = ~np.isnan(z_vals)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if pos == 0:
            if zi <= -k_ent:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif zi >= k_ent:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if abs(zi) <= k_sal or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(zi) <= k_sal or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto