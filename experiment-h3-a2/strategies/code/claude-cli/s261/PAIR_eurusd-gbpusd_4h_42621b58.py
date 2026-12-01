import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (40, 180, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "hold_max": (10, 90, "int"),
    "vol_floor": (0.05, 0.4, "float"),
}


def _compute_core(df_a, df_b, ma_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    spread = close_a / close_b
    media = spread.rolling(window=ma_n, min_periods=ma_n).mean()
    desv = spread.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    desv_rel = desv / media.replace(0.0, np.nan)
    # percentil expandido de la desviacion relativa hasta la barra actual,
    # solo con datos ya observados (sin usar el futuro)
    desv_rel_pctl = desv_rel.expanding(min_periods=ma_n).rank(pct=True)

    return spread, media, desv, z, desv_rel, desv_rel_pctl


def indicators(df_a, df_b, ma_n, z_in, z_out, hold_max, vol_floor):
    spread, media, desv, z, desv_rel, desv_rel_pctl = _compute_core(df_a, df_b, ma_n)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media_movil"] = media
    out["desv_tipica"] = desv
    out["z_score"] = z
    out["desv_relativa"] = desv_rel
    out["desv_relativa_pctl"] = desv_rel_pctl
    out["vol_ok"] = desv_rel_pctl >= vol_floor
    return out


def generate_signals(df_a, df_b, ma_n, z_in, z_out, hold_max, vol_floor):
    ind = indicators(df_a, df_b, ma_n, z_in, z_out, hold_max, vol_floor)
    z = ind["z_score"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    valid = ~np.isnan(z_vals)

    state = 0  # 0: plano, 1: largo spread, -1: corto spread
    bars_in_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            if state != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]
        v_ok = bool(vol_vals[i]) if not np.isnan(vol_vals[i]) else False

        if state == 0:
            if v_ok and zi <= -z_in:
                ent_l[i] = True
                state = 1
                bars_in_pos = 0
            elif v_ok and zi >= z_in:
                ent_c[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                sal_l[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                sal_c[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(ent_l, index=z.index)
    salidas_largo = pd.Series(sal_l, index=z.index)
    entradas_corto = pd.Series(ent_c, index=z.index)
    salidas_corto = pd.Series(sal_c, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto