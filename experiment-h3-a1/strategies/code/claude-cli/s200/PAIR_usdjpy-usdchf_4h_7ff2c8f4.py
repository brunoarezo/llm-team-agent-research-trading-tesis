import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_window": (20, 150, "int"),
    "lookback_z": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, beta_window, lookback_z, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    log_a = np.log(df_a["close"].loc[idx])
    log_b = np.log(df_b["close"].loc[idx])

    mean_a = log_a.rolling(beta_window).mean()
    mean_b = log_b.rolling(beta_window).mean()
    cov_ab = log_a.rolling(beta_window).cov(log_b)
    var_b = log_b.rolling(beta_window).var()

    beta = cov_ab / var_b.replace(0.0, np.nan)
    alpha = mean_a - beta * mean_b
    residual = log_a - (alpha + beta * log_b)

    resid_mean = residual.rolling(lookback_z).mean()
    resid_std = residual.rolling(lookback_z).std()
    zscore = (residual - resid_mean) / resid_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_usdjpy": log_a,
            "log_usdchf": log_b,
            "beta": beta,
            "alpha": alpha,
            "residual": residual,
            "resid_mean": resid_mean,
            "resid_std": resid_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, beta_window, lookback_z, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_window, lookback_z, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    idx = z.index
    z_vals = z.to_numpy()
    n = len(z_vals)

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    state = 0
    entry_bar = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entry:
                el[i] = True
                state = 1
                entry_bar = i
            elif zi > z_entry:
                ec[i] = True
                state = -1
                entry_bar = i
        elif state == 1:
            if zi > -z_exit or (i - entry_bar) >= hold_max:
                sl[i] = True
                state = 0
                entry_bar = -1
        elif state == -1:
            if zi < z_exit or (i - entry_bar) >= hold_max:
                sc[i] = True
                state = 0
                entry_bar = -1

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto