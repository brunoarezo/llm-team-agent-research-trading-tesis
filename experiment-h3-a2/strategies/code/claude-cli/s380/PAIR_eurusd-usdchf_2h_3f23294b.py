import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, ventana, ventana_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx].sort_index()
    close_b = close_b.loc[idx].sort_index()

    inv_b = 1.0 / close_b

    r_e = close_a.pct_change(periods=ventana)
    r_c = inv_b.pct_change(periods=ventana)

    d = r_e - r_c

    media = d.rolling(window=ventana_z).mean()
    desv = d.rolling(window=ventana_z).std(ddof=0)

    z = (d - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["r_e"] = r_e
    out["r_c"] = r_c
    out["d"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def indicators(df_a, df_b, ventana, ventana_z, umbral_z, hold_max):
    return _spread_z(df_a, df_b, ventana, ventana_z)


def generate_signals(df_a, df_b, ventana, ventana_z, umbral_z, hold_max):
    ind = _spread_z(df_a, df_b, ventana, ventana_z)
    z = ind["z"]
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    cruza_arriba_cero = (z > 0) & (z.shift(1) <= 0) & z_valid & z.shift(1).notna()
    cruza_abajo_cero = (z < 0) & (z.shift(1) >= 0) & z_valid & z.shift(1).notna()

    pos = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    z_vals = z.values
    arriba_vals = cruza_arriba_cero.values
    abajo_vals = cruza_abajo_cero.values
    valid_vals = z_valid.values

    el = np.zeros(len(idx), dtype=bool)
    sl = np.zeros(len(idx), dtype=bool)
    ec = np.zeros(len(idx), dtype=bool)
    sc = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue

        if pos == 1:
            barras_en_pos += 1
            if abajo_vals[i] or barras_en_pos >= hold_max:
                sl[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if arriba_vals[i] or barras_en_pos >= hold_max:
                sc[i] = True
                pos = 0
                barras_en_pos = 0

        if pos == 0:
            if z_vals[i] < -umbral_z:
                el[i] = True
                pos = 1
                barras_en_pos = 0
            elif z_vals[i] > umbral_z:
                ec[i] = True
                pos = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto