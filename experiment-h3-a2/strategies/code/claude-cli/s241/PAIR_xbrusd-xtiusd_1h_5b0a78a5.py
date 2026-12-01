import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (10, 300, "int"),
}


def _log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = np.log(df_a.loc[idx, "close"])
    b = np.log(df_b.loc[idx, "close"])
    spread = (a - b).sort_index()
    return spread


def indicators(df_a, df_b, z_n, z_entrada, z_salida, vol_max, hold_max):
    spread = _log_spread(df_a, df_b)

    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()
    zscore = (spread - media) / std

    mediana_std_500 = std.rolling(window=500, min_periods=z_n).median()
    regimen_ok = std <= (vol_max * mediana_std_500)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["zscore"] = zscore
    out["mediana_std_500"] = mediana_std_500
    out["regimen_ok"] = regimen_ok

    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, vol_max, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, vol_max, hold_max)
    z = ind["zscore"]
    regimen_ok = ind["regimen_ok"].fillna(False)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    regimen_vals = regimen_ok.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    e_l = np.zeros(n, dtype=bool)
    s_l = np.zeros(n, dtype=bool)
    e_c = np.zeros(n, dtype=bool)
    s_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            if valido and (zi >= -z_salida or barras_en_pos >= hold_max):
                s_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if valido and (zi <= z_salida or barras_en_pos >= hold_max):
                s_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto and valido and regimen_vals[i]:
            if zi <= -z_entrada:
                e_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi >= z_entrada:
                e_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(e_l, index=idx)
    salidas_largo = pd.Series(s_l, index=idx)
    entradas_corto = pd.Series(e_c, index=idx)
    salidas_corto = pd.Series(s_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto