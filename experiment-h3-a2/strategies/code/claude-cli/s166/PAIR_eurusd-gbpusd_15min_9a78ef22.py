import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (30, 300, "int"),
    "z_n": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    """
    Calcula el residuo log(eurusd) - beta*log(gbpusd), con beta estimada
    mediante regresion rodante (OLS de un solo regresor) sobre las
    ultimas beta_n barras ya cerradas, y su z-score sobre ventana z_n.

    Todo se calcula con rolling() estandar (sin center=True), por lo que
    cada valor en la barra i solo usa informacion de las barras <= i.
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(beta_n).mean()
    mean_b = log_b.rolling(beta_n).mean()
    mean_ab = (log_a * log_b).rolling(beta_n).mean()
    mean_bb = (log_b * log_b).rolling(beta_n).mean()

    cov_ab = mean_ab - mean_a * mean_b
    var_b = mean_bb - mean_b * mean_b

    beta = cov_ab / var_b.replace(0.0, np.nan)

    residual = log_a - beta * log_b

    resid_mean = residual.rolling(z_n).mean()
    resid_std = residual.rolling(z_n).std()

    zscore = (residual - resid_mean) / resid_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "beta": beta,
            "residual": residual,
            "resid_mean": resid_mean,
            "resid_std": resid_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    """
    Largo del spread (largo eurusd / corto gbpusd) cuando z < -z_entry.
    Corto del spread (corto eurusd / largo gbpusd) cuando z > +z_entry.

    Salida cuando el z-score cruza de vuelta hacia cero superando el
    nivel z_exit en valor absoluto, o cuando han pasado hold_max barras
    desde la entrada sin reversion. Se mantiene una sola posicion a la
    vez mediante una maquina de estados recorrida barra a barra, usando
    en cada paso unicamente el z-score de esa misma barra (ya cerrada) y
    decisiones tomadas en barras anteriores, por lo que no hay uso de
    informacion futura.
    """
    ind = indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    n = len(z)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    entry_bar = -1

    z_values = z.to_numpy()

    for i in range(n):
        z_i = z_values[i]
        if np.isnan(z_i):
            continue

        if position == 0:
            if z_i < -z_entry:
                entries_long[i] = True
                position = 1
                entry_bar = i
            elif z_i > z_entry:
                entries_short[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if z_i >= -z_exit or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_held = i - entry_bar
            if z_i <= z_exit or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                entry_bar = -1

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx, dtype=bool),
        pd.Series(exits_long, index=idx, dtype=bool),
        pd.Series(entries_short, index=idx, dtype=bool),
        pd.Series(exits_short, index=idx, dtype=bool),
    )