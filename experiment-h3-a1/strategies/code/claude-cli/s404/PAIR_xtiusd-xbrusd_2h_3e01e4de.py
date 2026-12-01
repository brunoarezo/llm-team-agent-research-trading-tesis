import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 250, "int"),
    "umbral_pos": (0.05, 0.3, "float"),
    "amplitud_min_bps": (20, 150, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, umbral_pos, amplitud_min_bps, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    roll_max = r.rolling(window=lookback, min_periods=lookback).max()
    roll_min = r.rolling(window=lookback, min_periods=lookback).min()

    rango = roll_max - roll_min
    rango_safe = rango.replace(0.0, np.nan)

    pos_rel = (r - roll_min) / rango_safe

    amplitud_bps = rango * 10000.0

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["rango"] = rango
    out["pos_rel"] = pos_rel
    out["amplitud_bps"] = amplitud_bps

    return out


def generate_signals(df_a, df_b, lookback, umbral_pos, amplitud_min_bps, hold_max):
    ind = indicators(df_a, df_b, lookback, umbral_pos, amplitud_min_bps, hold_max)

    pos_rel = ind["pos_rel"]
    amplitud_bps = ind["amplitud_bps"]

    valido = pos_rel.notna() & amplitud_bps.notna()
    amplitud_ok = amplitud_bps >= amplitud_min_bps

    barato = valido & amplitud_ok & (pos_rel < umbral_pos)
    caro = valido & amplitud_ok & (pos_rel > (1.0 - umbral_pos))

    n = len(pos_rel)
    entradas_largo = pd.Series(False, index=pos_rel.index)
    entradas_corto = pd.Series(False, index=pos_rel.index)
    salidas_largo = pd.Series(False, index=pos_rel.index)
    salidas_corto = pd.Series(False, index=pos_rel.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    pos_rel_vals = pos_rel.values
    barato_vals = barato.values
    caro_vals = caro.values

    for i in range(n):
        p = pos_rel_vals[i]
        p_valido = not np.isnan(p) if p is not None else False

        if en_largo:
            barras_en_pos += 1
            salir = False
            if p_valido and (p >= 0.4) and (p <= 0.6):
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if p_valido and (p >= 0.4) and (p <= 0.6):
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto