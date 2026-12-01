import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (20, 200, "int"),
    "k_ent": (1.0, 3.0, "float"),
    "k_sal": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_ma, k_ent, k_sal, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=n_ma, min_periods=n_ma).mean()
    desv = s.rolling(window=n_ma, min_periods=n_ma).std()
    z = (s - media) / desv

    desv_mediana = desv.rolling(window=250, min_periods=250).median()
    amplitud_suficiente = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["amplitud_suficiente"] = amplitud_suficiente
    return out


def generate_signals(df_a, df_b, n_ma, k_ent, k_sal, hold_max):
    ind = indicators(df_a, df_b, n_ma, k_ent, k_sal, hold_max)
    z = ind["z"]
    amplitud_suficiente = ind["amplitud_suficiente"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    amp_vals = amplitud_suficiente.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ampi = amp_vals[i]
        valido = not math.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            salir = (valido and abs(zi) <= k_sal) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iat[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (valido and abs(zi) <= k_sal) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iat[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto and valido and ampi:
            if zi <= -k_ent:
                entradas_largo.iat[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi >= k_ent:
                entradas_corto.iat[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto