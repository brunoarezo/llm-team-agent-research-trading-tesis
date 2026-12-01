import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vent": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "act_pct": (50, 95, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n_vent, z_in, act_pct, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    vol_a = df_a.loc[idx, "volume"]
    vol_b = df_b.loc[idx, "volume"]

    dif = close_a - close_b
    med = dif.rolling(n_vent).mean().shift(1)
    sd = dif.rolling(n_vent).std().shift(1)
    z = (dif - med) / sd

    vol_a_thr = vol_a.rolling(n_vent).quantile(act_pct / 100.0).shift(1)
    vol_b_thr = vol_b.rolling(n_vent).quantile(act_pct / 100.0).shift(1)

    activo = (vol_a > vol_a_thr) | (vol_b > vol_b_thr)

    out = pd.DataFrame(index=idx)
    out["dif"] = dif
    out["med"] = med
    out["sd"] = sd
    out["z"] = z
    out["vol_a_thr"] = vol_a_thr
    out["vol_b_thr"] = vol_b_thr
    out["activo"] = activo

    return out


def generate_signals(df_a, df_b, n_vent, z_in, act_pct, hold_max):
    ind = indicators(df_a, df_b, n_vent, z_in, act_pct, hold_max)
    idx = ind.index

    z = ind["z"]
    activo = ind["activo"]

    z_prev = z.shift(1)

    baratos = (z < -z_in) & activo
    caros = (z > z_in) & activo

    cruza_cero = (z_prev * z <= 0) & z_prev.notna() & z.notna()

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    activo_vals = activo.values
    baratos_vals = baratos.values
    caros_vals = caros.values
    cruza_vals = cruza_cero.values

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if pos == 0:
            if baratos_vals[i]:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif caros_vals[i]:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if cruza_vals[i] or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if cruza_vals[i] or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto