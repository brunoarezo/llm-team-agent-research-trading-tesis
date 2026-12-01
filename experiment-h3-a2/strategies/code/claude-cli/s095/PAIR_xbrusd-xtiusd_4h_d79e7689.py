import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (500, 2500, "int"),
    "confirm_bars": (2, 12, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "hold_max": (60, 400, "int"),
}


def indicators(df_a, df_b, lookback, confirm_bars, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = close_a - close_b
    media = spread.rolling(lookback, min_periods=lookback).mean()
    desv = spread.rolling(lookback, min_periods=lookback).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, confirm_bars, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, confirm_bars, entry_z, exit_z, hold_max)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    below = z < -entry_z
    above = z > entry_z

    # Confirmación: el signo se mantiene durante confirm_bars barras consecutivas
    below_confirmed = below.rolling(confirm_bars, min_periods=confirm_bars).sum() == confirm_bars
    above_confirmed = above.rolling(confirm_bars, min_periods=confirm_bars).sum() == confirm_bars

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    below_conf_vals = below_confirmed.to_numpy()
    above_conf_vals = above_confirmed.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valid = not math.isnan(zi) if zi == zi else False
        valid = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            if valid and zi >= -exit_z:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if valid and zi <= exit_z:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if valid and below_conf_vals[i]:
                ent_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif valid and above_conf_vals[i]:
                ent_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto