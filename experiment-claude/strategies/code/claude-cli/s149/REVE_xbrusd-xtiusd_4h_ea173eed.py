import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 150, "int"),      # ventana para media/desv del spread (z-score)
    "entry_z": (1.0, 3.0, "float"),    # umbral de |z| para abrir el spread
    "exit_z": (0.1, 1.5, "float"),     # umbral de |z| para cerrar el spread
    "disloc_n": (2, 20, "int"),        # barras usadas para medir el retorno de cada pata
    "disloc_mult": (1.2, 4.0, "float"),# cuantas veces debe dominar una pata a la otra
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, disloc_n, disloc_mult):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    s = log_a - log_b
    mean_s = s.rolling(lookback, min_periods=lookback).mean()
    std_s = s.rolling(lookback, min_periods=lookback).std()
    z = (s - mean_s) / std_s

    # retorno de cada pata en las ultimas disloc_n barras (causal: solo pasado y presente)
    ret_a = log_a.diff(disloc_n)
    ret_b = log_b.diff(disloc_n)
    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    # filtro: la dislocacion debe estar causada por UNA sola pata, no por deriva conjunta
    one_leg_dominates = (abs_ret_a >= disloc_mult * abs_ret_b) | (
        abs_ret_b >= disloc_mult * abs_ret_a
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = s
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["z"] = z
    out["ret_a_n"] = ret_a
    out["ret_b_n"] = ret_b
    out["abs_ret_a_n"] = abs_ret_a
    out["abs_ret_b_n"] = abs_ret_b
    out["dislocation_filter"] = one_leg_dominates
    out["entry_z_level"] = entry_z
    out["exit_z_level"] = exit_z
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, disloc_n, disloc_mult):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, disloc_n, disloc_mult)

    z = ind["z"]
    filt = ind["dislocation_filter"]

    # condiciones "crudas" (sin estado) sobre barras cerradas
    long_raw = (z < -entry_z) & filt      # spread barato -> largo el spread
    short_raw = (z > entry_z) & filt      # spread caro -> corto el spread
    exit_z_cond = z.abs() < exit_z

    n = len(ind)
    idx = ind.index

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    long_raw_v = long_raw.to_numpy()
    short_raw_v = short_raw.to_numpy()
    exit_cond_v = exit_z_cond.to_numpy()

    position = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    hold_max = 3 * lookback  # limite de barras en posicion; escala con la ventana del z-score
    # nota: hold_max no es un parametro libre nuevo, se deriva de lookback y disloc_n
    hold_max = max(hold_max, 4 * disloc_n)

    for i in range(n):
        if position == 0:
            if long_raw_v[i]:
                entries_long[i] = True
                position = 1
                entry_bar = i
            elif short_raw_v[i]:
                entries_short[i] = True
                position = -1
                entry_bar = i
        elif position == 1:
            bars_held = i - entry_bar
            if exit_cond_v[i] or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                entry_bar = -1
        elif position == -1:
            bars_held = i - entry_bar
            if exit_cond_v[i] or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto