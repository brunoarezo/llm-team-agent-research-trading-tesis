import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "acc_n": (5, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "act_mult": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, acc_n, z_entry, act_mult, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    close_a = a["close"]
    close_b = b["close"]

    r1 = np.log(close_a / close_a.shift(acc_n))
    r2 = np.log(close_b / close_b.shift(acc_n))
    d = r1 - r2

    mean_d = d.rolling(lookback).mean()
    std_d = d.rolling(lookback).std()
    z = (d - mean_d) / std_d

    vol_a_mean = a["volume"].rolling(lookback).mean()
    vol_b_mean = b["volume"].rolling(lookback).mean()
    act_ok = (a["volume"] > act_mult * vol_a_mean) & (b["volume"] > act_mult * vol_b_mean)

    cross_zero = z.abs() < 0.25

    out = pd.DataFrame(
        {
            "r1": r1,
            "r2": r2,
            "d": d,
            "mean_d": mean_d,
            "std_d": std_d,
            "z": z,
            "vol_a_mean": vol_a_mean,
            "vol_b_mean": vol_b_mean,
            "act_ok": act_ok,
            "cross_zero": cross_zero,
        },
        index=idx,
    )

    return out


def generate_signals(df_a, df_b, lookback, acc_n, z_entry, act_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, acc_n, z_entry, act_mult, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    act_ok = ind["act_ok"].fillna(False).to_numpy()
    cross_zero = ind["cross_zero"].fillna(False).to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_held = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if act_ok[i] and zi < -z_entry:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif act_ok[i] and zi > z_entry:
                entradas_corto[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if cross_zero[i] or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if cross_zero[i] or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto