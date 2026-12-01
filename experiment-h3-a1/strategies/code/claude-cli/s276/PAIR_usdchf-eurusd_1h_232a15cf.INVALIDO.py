import pandas as pd
import numpy as np
import math

# Estrategia de pares EUR/CHF implícito: reversión del ancla del SNB
# s = log(usdchf) + log(eurusd) = log(EURCHF implícito), el USD se cancela.
PARAM_SPACE = {
    "anchor_n": (100, 600, "int"),    # ventana SMA del ancla de política (largo plazo)
    "vol_n": (10, 60, "int"),         # ventana de volatilidad reciente del spread
    "z_in": (1.0, 3.0, "float"),      # umbral de entrada en desviaciones normalizadas
    "z_out": (0.0, 1.0, "float"),     # umbral de salida (restitución del ancla)
    "hold_max": (6, 120, "int"),      # máximo de barras en posición
}


def indicators(df_a, df_b, anchor_n, vol_n, z_in, z_out, hold_max):
    # df_a = usdchf, df_b = eurusd (orden declarado en "Instrumentos")
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)          # log(EURCHF implícito)
    anchor = s.rolling(anchor_n).mean()             # ancla de política (SMA larga)
    d = s - anchor                                   # desviación respecto al ancla

    diff_s = s.diff()                                 # variaciones barra a barra del spread
    vol = diff_s.rolling(vol_n).std()                 # volatilidad reciente del spread

    denom = (vol * math.sqrt(anchor_n)).replace(0.0, np.nan)
    z = d / denom                                     # desviación normalizada por vol reciente

    d_abs = d.abs()
    d_abs_prev = d_abs.shift(1)
    narrowing = d_abs < d_abs_prev                    # la dislocación dejó de ampliarse

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["anchor"] = anchor
    out["d"] = d
    out["vol"] = vol
    out["z"] = z
    out["d_abs"] = d_abs
    out["narrowing"] = narrowing
    return out


def generate_signals(df_a, df_b, anchor_n, vol_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, anchor_n, vol_n, z_in, z_out, hold_max)
    z = ind["z"]
    narrowing = ind["narrowing"].fillna(False)

    z_stop = z_in * 1.8  # z_stop > z_in siempre: dislocación informada, no ruido de cobertura

    raw_long_in = ((z < -z_in) & narrowing).fillna(False)
    raw_short_in = ((z > z_in) & narrowing).fillna(False)

    idx = z.index
    n = len(z)
    z_vals = z.values
    long_in_vals = raw_long_in.values
    short_in_vals = raw_short_in.values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0     # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi)

        if position == 0:
            if long_in_vals[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif short_in_vals[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            close_now = False
            if zi_valid and abs(zi) <= z_out:
                close_now = True
            if zi_valid and abs(zi) >= z_stop:
                close_now = True
            if bars_in_pos >= hold_max:
                close_now = True

            if close_now:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short