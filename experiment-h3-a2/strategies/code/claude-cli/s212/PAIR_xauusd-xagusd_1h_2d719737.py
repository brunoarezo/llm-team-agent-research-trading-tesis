import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_largo": (100, 700, "int"),
    "z_entrada": (1.5, 4.0, "float"),
    "amp_n": (10, 60, "int"),
    "amp_mult": (1.2, 3.0, "float"),
    "hold_max": (24, 300, "int"),
}


def indicators(df_a, df_b, ma_largo, z_entrada, amp_n, amp_mult, hold_max):
    idx = df_a.index

    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    # log-ratio del spread (barras cerradas, sin ver el futuro)
    r = np.log(close_a) - np.log(close_b)

    # anclaje: media y desviacion MUY largas (absorben la deriva lenta)
    ma = r.rolling(window=ma_largo, min_periods=ma_largo).mean()
    std = r.rolling(window=ma_largo, min_periods=ma_largo).std()
    std_safe = std.replace(0.0, np.nan)

    z = (r - ma) / std_safe

    # residuo respecto al ancla largo
    resid = r - ma

    # amplitud reciente del residuo: rango (max-min) en las ultimas amp_n barras
    resid_max = resid.rolling(window=amp_n, min_periods=amp_n).max()
    resid_min = resid.rolling(window=amp_n, min_periods=amp_n).min()
    rango_resid = resid_max - resid_min

    # nivel "normal" de ese rango, medido tambien de forma larga y causal
    rango_medio = rango_resid.rolling(window=ma_largo, min_periods=ma_largo).mean()

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = r
    out["ma_larga"] = ma
    out["std_larga"] = std
    out["z"] = z
    out["residuo"] = resid
    out["rango_residuo"] = rango_resid
    out["rango_medio"] = rango_medio
    out["umbral_amplitud"] = amp_mult * rango_medio
    return out


def generate_signals(df_a, df_b, ma_largo, z_entrada, amp_n, amp_mult, hold_max):
    ind = indicators(df_a, df_b, ma_largo, z_entrada, amp_n, amp_mult, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    rango_resid = ind["rango_residuo"].to_numpy()
    rango_medio = ind["rango_medio"].to_numpy()

    valid = ~(np.isnan(z) | np.isnan(rango_resid) | np.isnan(rango_medio))

    dislocacion_amplia = valid & (rango_resid > amp_mult * rango_medio)

    # Spread BARATO: r muy por debajo de su media larga -> largo del spread
    cond_largo = valid & dislocacion_amplia & (z < -z_entrada)
    # Spread CARO: r muy por encima de su media larga -> corto del spread
    cond_corto = valid & dislocacion_amplia & (z > z_entrada)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    entry_i = -1

    for i in range(n):
        if pos == 0:
            if cond_largo[i]:
                entradas_largo[i] = True
                pos = 1
                entry_i = i
            elif cond_corto[i]:
                entradas_corto[i] = True
                pos = -1
                entry_i = i
        elif pos == 1:
            bars_held = i - entry_i
            z_i = z[i]
            reverted = (not np.isnan(z_i)) and (z_i >= 0.0)
            timed_out = bars_held >= hold_max
            no_data = np.isnan(z_i)
            if reverted or timed_out or no_data:
                salidas_largo[i] = True
                pos = 0
        elif pos == -1:
            bars_held = i - entry_i
            z_i = z[i]
            reverted = (not np.isnan(z_i)) and (z_i <= 0.0)
            timed_out = bars_held >= hold_max
            no_data = np.isnan(z_i)
            if reverted or timed_out or no_data:
                salidas_corto[i] = True
                pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto