import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (50, 600, "int"),
    "min_sigma_pct": (5, 50, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, min_sigma_pct):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index).ffill()

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    # mu y sigma calculados con datos hasta la barra anterior inclusive (sin lookahead)
    mu = spread.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    sigma = spread.rolling(window=ventana, min_periods=ventana).std().shift(1)
    sigma = sigma.mask(sigma <= 0, np.nan)

    z = (spread - mu) / sigma

    # percentil bajo causal de sigma sobre las ultimas 250 lecturas (solo pasado/presente)
    sigma_pct = sigma.rolling(window=250, min_periods=50).quantile(min_sigma_pct / 100.0)
    vol_ok = sigma > sigma_pct

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mu"] = mu
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_pct_threshold"] = sigma_pct
    out["vol_ok"] = vol_ok.astype(float)
    out["entry_upper"] = entry_z
    out["entry_lower"] = -entry_z
    out["exit_upper"] = exit_z
    out["exit_lower"] = -exit_z
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, min_sigma_pct):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, min_sigma_pct)
    z = ind["z"]
    vol_ok = ind["vol_ok"] > 0.5

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    z_vals = z.values
    vol_vals = vol_ok.values

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if vol_vals[i] and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_vals[i] and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < exit_z or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto