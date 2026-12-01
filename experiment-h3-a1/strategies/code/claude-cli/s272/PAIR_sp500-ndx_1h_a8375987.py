import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "shock_thr": (0.002, 0.02, "float"),
    "hold_max": (10, 200, "int"),
}

# Ventana fija (en barras) para medir el retorno de cada pata al detectar
# un choque unilateral. No es libre porque solo define la escala del
# choque, no altera la lógica de entrada/salida por sí sola.
_K_SHOCK = 3


def indicators(df_a, df_b, lookback, z_entry, z_exit, shock_thr, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    mean_r = r.rolling(lookback).mean()
    std_r = r.rolling(lookback).std()
    z = (r - mean_r) / std_r

    ret_k_a = close_a.pct_change(_K_SHOCK)
    ret_k_b = close_b.pct_change(_K_SHOCK)

    shock_a_moved = (ret_k_a.abs() > shock_thr) & (ret_k_b.abs() < shock_thr / 2.0)
    shock_b_moved = (ret_k_b.abs() > shock_thr) & (ret_k_a.abs() < shock_thr / 2.0)
    unilateral_shock = (shock_a_moved | shock_b_moved).astype(bool)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["z"] = z
    out["ret_k_a"] = ret_k_a
    out["ret_k_b"] = ret_k_b
    out["unilateral_shock"] = unilateral_shock
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, shock_thr, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, shock_thr, hold_max)
    z_vals = ind["z"].values
    shock_vals = ind["unilateral_shock"].values
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    stop_level = z_entry + 1.5

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        zi = z_vals[i]
        if not np.isfinite(zi):
            continue
        si = bool(shock_vals[i])

        if position == 0:
            if si and zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                entry_i = i
            elif si and zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                entry_i = i

        elif position == 1:
            bars_held = i - entry_i
            if abs(zi) < z_exit or bars_held >= hold_max or zi < -stop_level:
                salidas_largo.iloc[i] = True
                position = 0
                entry_i = -1

        elif position == -1:
            bars_held = i - entry_i
            if abs(zi) < z_exit or bars_held >= hold_max or zi > stop_level:
                salidas_corto.iloc[i] = True
                position = 0
                entry_i = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto