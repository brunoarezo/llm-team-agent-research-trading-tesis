import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "n_disloc": (2, 15, "int"),
    "ratio_disloc": (1.2, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}

# Umbral de reversión del z-score para salir cuando el spread ya volvió a su media.
_EXIT_Z = 0.4


def indicators(df_a, df_b, ventana, umbral_z, n_disloc, ratio_disloc, hold_max):
    # df_a = usdcad, df_b = usdchf
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    # Retorno acumulado (log) de las últimas n_disloc barras en cada pata,
    # para saber si la dislocación viene de una sola pata y no del dólar común.
    ret_a_n = log_a - log_a.shift(n_disloc)
    ret_b_n = log_b - log_b.shift(n_disloc)
    abs_ret_a_n = ret_a_n.abs()
    abs_ret_b_n = ret_b_n.abs()

    disloc_ratio_b_over_a = abs_ret_b_n / abs_ret_a_n.replace(0.0, np.nan)
    disloc_ratio_a_over_b = abs_ret_a_n / abs_ret_b_n.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["ret_a_n"] = ret_a_n
    out["ret_b_n"] = ret_b_n
    out["abs_ret_a_n"] = abs_ret_a_n
    out["abs_ret_b_n"] = abs_ret_b_n
    out["disloc_ratio_b_over_a"] = disloc_ratio_b_over_a
    out["disloc_ratio_a_over_b"] = disloc_ratio_a_over_b
    out["umbral_z_upper"] = umbral_z
    out["umbral_z_lower"] = -umbral_z
    out["ratio_disloc"] = ratio_disloc
    out["hold_max_bars"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, n_disloc, ratio_disloc, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, n_disloc, ratio_disloc, hold_max)

    idx = df_a.index
    z_vals = ind["zscore"].values
    ra_vals = ind["abs_ret_a_n"].values
    rb_vals = ind["abs_ret_b_n"].values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    n = len(idx)
    for i in range(n):
        zi = z_vals[i]
        rai = ra_vals[i]
        rbi = rb_vals[i]

        if np.isnan(zi) or np.isnan(rai) or np.isnan(rbi):
            if position != 0:
                bars_held += 1
            continue

        if position == 0:
            # Dislocación concentrada en usdchf -> spread barato -> largo el spread
            cheap = (zi < -umbral_z) and (rbi >= ratio_disloc * rai)
            # Dislocación concentrada en usdcad -> spread caro -> corto el spread
            expensive = (zi > umbral_z) and (rai >= ratio_disloc * rbi)

            if cheap and not expensive:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif expensive and not cheap:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if abs(zi) < _EXIT_Z or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if abs(zi) < _EXIT_Z or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto