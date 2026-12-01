import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (50, 300, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "sigma_lookback": (100, 1000, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, sigma_lookback):
    # df_a = usdchf, df_b = eurusd
    log_a = np.log(df_a["close"].astype(float))
    log_b = np.log(df_b["close"].astype(float))

    s = (log_a + log_b).rename("s")

    mu = s.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    sigma = s.rolling(window=ventana, min_periods=ventana).std(ddof=1).shift(1)

    z = (s - mu) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    sigma_median = sigma.rolling(
        window=sigma_lookback, min_periods=sigma_lookback
    ).median()

    valid = sigma > sigma_median

    out = pd.DataFrame(index=s.index.copy())
    out["log_usdchf"] = log_a
    out["log_eurusd"] = log_b
    out["s"] = s
    out["mu"] = mu
    out["sigma"] = sigma
    out["sigma_median"] = sigma_median
    out["z"] = z
    out["valid"] = valid.fillna(False)

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, sigma_lookback):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, sigma_lookback)

    idx = ind.index.copy()
    n = len(idx)

    z_vals = np.asarray(ind["z"].to_numpy(), dtype=float).copy()
    valid_vals = np.asarray(ind["valid"].to_numpy(), dtype=bool).copy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zt = z_vals[i]
        vt = valid_vals[i]

        if np.isnan(zt):
            continue

        if position == 0:
            if vt and zt < -entry_z:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif vt and zt > entry_z:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_cond = (abs(zt) < exit_z) or (bars_in_pos >= hold_max)
            if exit_cond:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo_s = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto_s = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto_s = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s