import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "disloc_mult": (1.0, 4.0, "float"),
    "hold_max": (12, 240, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, disloc_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b

    media = r.rolling(lookback, min_periods=lookback).mean()
    desv = r.rolling(lookback, min_periods=lookback).std()
    z = (r - media) / desv

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    ret_diff = ret_a - ret_b

    vol_a = ret_a.rolling(24, min_periods=24).std()

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ret_diff"] = ret_diff
    out["vol_a_24"] = vol_a
    out["disloc_threshold"] = disloc_mult * vol_a
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, disloc_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, disloc_mult, hold_max)

    z = ind["z"]
    ret_diff = ind["ret_diff"]
    umbral_disloc = ind["disloc_threshold"]

    valid = z.notna() & ret_diff.notna() & umbral_disloc.notna()

    # Spread barato: z muy negativo y la pata A (ltc) cayó mucho más que B (btc)
    cond_barato = valid & (z < -z_entry) & (ret_diff < -umbral_disloc)
    # Spread caro: z muy positivo y la pata A (ltc) subió mucho más que B (btc)
    cond_caro = valid & (z > z_entry) & (ret_diff > umbral_disloc)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    idx = df_a.index
    z_vals = z.values
    barato_vals = cond_barato.values
    caro_vals = cond_caro.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                sc[i] = True
                position = 0
                bars_in_pos = 0
        else:
            if barato_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif caro_vals[i]:
                ec[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto