import pandas as pd
import numpy as np

PARAM_SPACE = {
    "acum_n": (5, 40, "int"),
    "vol_n": (10, 60, "int"),
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _normalizado(df, acum_n, vol_n):
    ret = df["close"].pct_change()
    ret_acum = df["close"].pct_change(acum_n)
    vol = ret.rolling(vol_n).std()
    return ret_acum / vol


def indicators(df_a, df_b, acum_n, vol_n, z_n, z_in, hold_max):
    norm_a = _normalizado(df_a, acum_n, vol_n)
    norm_b = _normalizado(df_b, acum_n, vol_n)

    spread = norm_a - norm_b
    media = spread.rolling(z_n).mean()
    desv = spread.rolling(z_n).std()
    zscore = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, acum_n, vol_n, z_n, z_in, hold_max):
    ind = indicators(df_a, df_b, acum_n, vol_n, z_n, z_in, hold_max)
    z = ind["zscore"]

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.to_numpy()
    n = len(z_vals)

    idx_entradas_largo = np.zeros(n, dtype=bool)
    idx_salidas_largo = np.zeros(n, dtype=bool)
    idx_entradas_corto = np.zeros(n, dtype=bool)
    idx_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        z_prev = z_vals[i - 1] if i > 0 else np.nan

        if np.isnan(zi):
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        cruce_cero = False
        if not np.isnan(z_prev):
            if (z_prev < 0 and zi >= 0) or (z_prev > 0 and zi <= 0):
                cruce_cero = True

        if en_largo:
            barras_en_pos += 1
            if cruce_cero or barras_en_pos >= hold_max:
                idx_salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if cruce_cero or barras_en_pos >= hold_max:
                idx_salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if zi < -z_in:
                idx_entradas_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > z_in:
                idx_entradas_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(idx_entradas_largo, index=df_a.index)
    salidas_largo = pd.Series(idx_salidas_largo, index=df_a.index)
    entradas_corto = pd.Series(idx_entradas_corto, index=df_a.index)
    salidas_corto = pd.Series(idx_salidas_corto, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto