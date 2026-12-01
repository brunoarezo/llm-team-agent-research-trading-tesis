import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "vol_n": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, ma_n, vol_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ma_n, min_periods=ma_n).mean()

    ret_ratio = log_ratio.diff()
    vol = ret_ratio.rolling(window=vol_n, min_periods=vol_n).std()
    sigma = vol * np.sqrt(float(ma_n))

    z_score = (log_ratio - media) / sigma

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z_score"] = z_score
    return out


def generate_signals(df_a, df_b, ma_n, vol_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, ma_n, vol_n, z_in, z_out, hold_max)

    z = ind["z_score"].shift(1)

    valid = z.notna()

    entradas_largo = valid & (z < -z_in)
    entradas_corto = valid & (z > z_in)

    dentro_banda = valid & (z.abs() < z_out)

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_desde_entrada = 0

    idx = z.index
    for i in range(n):
        if en_largo:
            barras_desde_entrada += 1
            if dentro_banda.iloc[i] or barras_desde_entrada >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_desde_entrada = 0
        elif en_corto:
            barras_desde_entrada += 1
            if dentro_banda.iloc[i] or barras_desde_entrada >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_desde_entrada = 0

        if not en_largo and not en_corto:
            if entradas_largo.iloc[i]:
                en_largo = True
                barras_desde_entrada = 0
            elif entradas_corto.iloc[i]:
                en_corto = True
                barras_desde_entrada = 0

    entradas_largo = entradas_largo & (~entradas_corto)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto