import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "max_hold": (5, 80, "int"),
    "vol_min_pct": (0.1, 0.6, "float"),
}


def _compute_core(df_a, df_b, z_win):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)

    media = ratio.rolling(window=z_win, min_periods=z_win).mean()
    desv = ratio.rolling(window=z_win, min_periods=z_win).std()

    z = (ratio - media) / desv

    vol_lookback = z_win * 4
    vol_rank = desv.rolling(window=vol_lookback, min_periods=vol_lookback).rank(pct=True)

    return ratio, media, desv, z, vol_rank


def indicators(df_a, df_b, z_win, z_entrada, z_salida, max_hold, vol_min_pct):
    ratio, media, desv, z, vol_rank = _compute_core(df_a, df_b, z_win)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = ratio
    out["media_ratio"] = media
    out["desv_ratio"] = desv
    out["z_score"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, max_hold, vol_min_pct):
    ratio, media, desv, z, vol_rank = _compute_core(df_a, df_b, z_win)

    idx = df_a.index
    n = len(idx)

    valid = z.notna() & vol_rank.notna()
    vol_ok = vol_rank >= vol_min_pct

    raw_entrada_largo = valid & vol_ok & (z < -z_entrada)
    raw_entrada_corto = valid & vol_ok & (z > z_entrada)
    raw_salida_cond = z.notna() & (z.abs() < z_salida)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    raw_el = raw_entrada_largo.values
    raw_ec = raw_entrada_corto.values
    raw_sal = raw_salida_cond.values

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if raw_el[i]:
                ent_l[i] = True
                posicion = 1
                barras_en_pos = 0
            elif raw_ec[i]:
                ent_c[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if raw_sal[i] or barras_en_pos >= max_hold:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if raw_sal[i] or barras_en_pos >= max_hold:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto