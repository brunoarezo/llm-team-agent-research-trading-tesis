import numpy as np
import pandas as pd

PARAM_SPACE = {
    "impulso_n": (5, 60, "int"),
    "vol_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "retro": (0.2, 0.9, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, impulso_n, vol_n, z_entrada, retro, hold_max):
    # df_a = gbpusd, df_b = eurusd
    r = np.log(df_a["close"]) - np.log(df_b["close"])
    r_anchor = r.shift(impulso_n)
    d = r - r_anchor
    vol_d = d.rolling(vol_n).std()
    z = d / vol_d

    out = pd.DataFrame(
        {
            "r": r,
            "r_anchor": r_anchor,
            "d": d,
            "vol_d": vol_d,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, impulso_n, vol_n, z_entrada, retro, hold_max):
    ind = indicators(df_a, df_b, impulso_n, vol_n, z_entrada, retro, hold_max)
    r = ind["r"].to_numpy()
    d = ind["d"].to_numpy()
    z = ind["z"].to_numpy()
    n = len(r)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0        # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    r_target = np.nan

    for i in range(n):
        zi = z[i]
        ri = r[i]
        di = d[i]
        valid = not (np.isnan(zi) or np.isnan(ri) or np.isnan(di))

        if state == 0:
            if valid and zi <= -z_entrada:
                entries_long[i] = True
                state = 1
                entry_bar = i
                r_target = ri - retro * di   # di<0 -> target por encima de la entrada
            elif valid and zi >= z_entrada:
                entries_short[i] = True
                state = -1
                entry_bar = i
                r_target = ri - retro * di   # di>0 -> target por debajo de la entrada

        elif state == 1:
            bars_held = i - entry_bar
            recovered = (not np.isnan(ri)) and (ri >= r_target)
            if recovered or bars_held >= hold_max:
                exits_long[i] = True
                state = 0
                entry_bar = -1
                r_target = np.nan

        elif state == -1:
            bars_held = i - entry_bar
            recovered = (not np.isnan(ri)) and (ri <= r_target)
            if recovered or bars_held >= hold_max:
                exits_short[i] = True
                state = 0
                entry_bar = -1
                r_target = np.nan

    idx = df_a.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto