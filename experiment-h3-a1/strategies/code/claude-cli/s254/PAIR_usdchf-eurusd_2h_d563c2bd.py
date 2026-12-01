import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_beta": (20, 120, "int"),
    "res_win": (5, 40, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _common_index(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    return idx


def indicators(df_a, df_b, n_beta, res_win, z_entry, z_exit, hold_max):
    # df_a = usdchf, df_b = eurusd (según el orden de "Instrumentos" del bloque)
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()

    # Beta rodante de ret_usdchf sobre ret_eurusd (esperada negativa)
    cov_ab = ret_a.rolling(n_beta, min_periods=n_beta).cov(ret_b)
    var_b = ret_b.rolling(n_beta, min_periods=n_beta).var()
    beta = cov_ab / var_b

    # Residuo de la regresión, usando solo información de la barra actual y anteriores
    residual = ret_a - beta * ret_b

    # Residuo acumulado sobre las últimas res_win barras y su normalización
    cum_residual = residual.rolling(res_win, min_periods=res_win).sum()
    resid_std = residual.rolling(res_win, min_periods=res_win).std()

    zscore = cum_residual / (resid_std * np.sqrt(res_win))

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "beta": beta,
            "residual": residual,
            "cum_residual": cum_residual,
            "resid_std": resid_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_beta, res_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_beta, res_win, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if should_exit:
                if state == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short