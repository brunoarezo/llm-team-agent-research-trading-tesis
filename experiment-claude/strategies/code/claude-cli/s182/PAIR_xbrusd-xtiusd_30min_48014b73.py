import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (50, 400, "int"),
    "k": (0.5, 4.0, "float"),
    "conc_min": (1.2, 6.0, "float"),
    "act_min": (1.0, 3.0, "float"),
    "rev_frac": (0.2, 1.0, "float"),
}

HOLD_MAX_BARS = 16  # horizonte fijo corto (8h en barras de 30min) para capturar la devolucion antes de que derive el diferencial real


def indicators(df_a, df_b, ventana, k, conc_min, act_min, rev_frac):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))
    d = r_a - r_b
    sigma = d.rolling(window=ventana, min_periods=ventana).std()
    z = d / sigma

    upper_band = k * sigma
    lower_band = -k * sigma

    abs_r_a = r_a.abs()
    abs_r_b = r_b.abs()

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    # media historica de volumen, excluyendo la barra actual de su propia base
    vol_a_avg = vol_a.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    vol_b_avg = vol_b.rolling(window=ventana, min_periods=ventana).mean().shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["abs_r_a"] = abs_r_a
    out["abs_r_b"] = abs_r_b
    out["vol_a"] = vol_a
    out["vol_a_avg"] = vol_a_avg
    out["vol_b"] = vol_b
    out["vol_b_avg"] = vol_b_avg
    return out


def generate_signals(df_a, df_b, ventana, k, conc_min, act_min, rev_frac):
    ind = indicators(df_a, df_b, ventana, k, conc_min, act_min, rev_frac)
    idx = ind.index

    d = ind["d"]
    sigma = ind["sigma"]
    abs_r_a = ind["abs_r_a"]
    abs_r_b = ind["abs_r_b"]
    vol_a = ind["vol_a"]
    vol_a_avg = ind["vol_a_avg"]
    vol_b = ind["vol_b"]
    vol_b_avg = ind["vol_b_avg"]

    # SPREAD BARATO: dislocacion viene de la pata B (xtiusd) -> largo el spread
    entry_long_cond = (
        (d < -k * sigma)
        & (abs_r_b > conc_min * abs_r_a)
        & (vol_b > act_min * vol_b_avg)
    ).fillna(False)

    # SPREAD CARO: dislocacion viene de la pata A (xbrusd) -> corto el spread
    entry_short_cond = (
        (d > k * sigma)
        & (abs_r_a > conc_min * abs_r_b)
        & (vol_a > act_min * vol_a_avg)
    ).fillna(False)

    n = len(idx)
    d_vals = d.values
    entry_long_vals = entry_long_cond.values
    entry_short_vals = entry_short_cond.values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    entry_d = 0.0
    bars_held = 0

    for i in range(n):
        di = d_vals[i]

        if position == 0:
            if entry_long_vals[i]:
                position = 1
                entry_d = di
                bars_held = 0
                entradas_largo[i] = True
            elif entry_short_vals[i]:
                position = -1
                entry_d = di
                bars_held = 0
                entradas_corto[i] = True
        else:
            bars_held += 1
            if np.isnan(di):
                continue

            target = rev_frac * abs(entry_d)

            if position == 1:
                reverted = di - entry_d
                if reverted >= target or bars_held >= HOLD_MAX_BARS:
                    salidas_largo[i] = True
                    position = 0
            elif position == -1:
                reverted = entry_d - di
                if reverted >= target or bars_held >= HOLD_MAX_BARS:
                    salidas_corto[i] = True
                    position = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto