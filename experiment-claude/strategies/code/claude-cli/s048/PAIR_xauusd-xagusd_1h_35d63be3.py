import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_win": (5, 40, "int"),
    "beta_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _residual_z(df_a, df_b, ret_win, beta_win):
    close_g = df_a["close"]
    close_s = df_b["close"]

    log_g = np.log(close_g)
    log_s = np.log(close_s)

    # Retorno log acumulado de ret_win barras, usando solo barras cerradas
    r_g = log_g - log_g.shift(ret_win)
    r_s = log_s - log_s.shift(ret_win)

    # Beta rodante de r_s sobre r_g (regresión simple sin intercepto,
    # equivalente a cov/var), calculada solo con datos pasados/cerrados
    cov = r_s.rolling(beta_win).cov(r_g)
    var = r_g.rolling(beta_win).var()
    beta = cov / var.replace(0.0, np.nan)

    residual = r_s - beta * r_g

    mean = residual.rolling(beta_win).mean()
    std = residual.rolling(beta_win).std()
    z = (residual - mean) / std.replace(0.0, np.nan)

    return r_g, r_s, beta, residual, mean, std, z


def indicators(df_a, df_b, ret_win, beta_win, z_entry, hold_max):
    r_g, r_s, beta, residual, mean, std, z = _residual_z(df_a, df_b, ret_win, beta_win)

    out = pd.DataFrame(index=df_a.index)
    out["ret_gold"] = r_g
    out["ret_silver"] = r_s
    out["beta"] = beta
    out["residual"] = residual
    out["residual_mean"] = mean
    out["residual_std"] = std
    out["z_residual"] = z
    return out


def generate_signals(df_a, df_b, ret_win, beta_win, z_entry, hold_max):
    _, _, _, _, _, _, z = _residual_z(df_a, df_b, ret_win, beta_win)

    n = len(z)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # Sin dato válido: no se puede evaluar cruce ni entrada nueva
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= 0.0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= 0.0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short