import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anchor_n": (60, 300, "int"),
    "vol_n": (10, 60, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, anchor_n, vol_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    log_ratio = np.log(ratio)

    anchor = ratio.rolling(anchor_n, min_periods=anchor_n).mean()
    log_anchor = np.log(anchor)

    d = log_ratio - log_anchor
    sigma = d.rolling(vol_n, min_periods=vol_n).std()

    d_prev1 = d.shift(1)
    d_prev2 = d.shift(2)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["anchor"] = anchor
    out["d"] = d
    out["sigma"] = sigma
    out["d_prev1"] = d_prev1
    out["d_prev2"] = d_prev2
    out["z"] = d / sigma
    return out


def generate_signals(df_a, df_b, anchor_n, vol_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, anchor_n, vol_n, z_entry, z_exit, hold_max)

    d = ind["d"]
    sigma = ind["sigma"]
    d_prev1 = ind["d_prev1"]
    d_prev2 = ind["d_prev2"]

    valid = sigma.notna() & d.notna() & d_prev1.notna() & d_prev2.notna() & (sigma > 0)

    # Dislocación ya materializada: la desviación previa se está profundizando
    # respecto a dos barras atrás (barato haciéndose más barato, caro más caro).
    deepening_cheap = d_prev1 < d_prev2
    deepening_expensive = d_prev1 > d_prev2

    cheap = valid & (d < -z_entry * sigma) & deepening_cheap
    expensive = valid & (d > z_entry * sigma) & deepening_expensive

    entradas_largo = cheap & ~expensive
    entradas_corto = expensive & ~cheap

    exit_gap = valid & (d.abs() < z_exit * sigma)

    n = len(d)
    salidas_largo = pd.Series(False, index=d.index)
    salidas_corto = pd.Series(False, index=d.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    idx = d.index
    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    exit_gap_arr = exit_gap.values

    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)
    ent_largo_arr = np.zeros(n, dtype=bool)
    ent_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        # Gestionar salidas primero según estado de posición vigente
        if in_long:
            bars_in_pos += 1
            if exit_gap_arr[i] or bars_in_pos >= hold_max:
                sal_largo_arr[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if exit_gap_arr[i] or bars_in_pos >= hold_max:
                sal_corto_arr[i] = True
                in_short = False
                bars_in_pos = 0

        # Evaluar entradas solo si no hay posición abierta tras la gestión de salida
        if not in_long and not in_short:
            if entradas_largo_arr[i]:
                ent_largo_arr[i] = True
                in_long = True
                bars_in_pos = 0
            elif entradas_corto_arr[i]:
                ent_corto_arr[i] = True
                in_short = True
                bars_in_pos = 0

    entradas_largo_final = pd.Series(ent_largo_arr, index=idx)
    salidas_largo_final = pd.Series(sal_largo_arr, index=idx)
    entradas_corto_final = pd.Series(ent_corto_arr, index=idx)
    salidas_corto_final = pd.Series(sal_corto_arr, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final