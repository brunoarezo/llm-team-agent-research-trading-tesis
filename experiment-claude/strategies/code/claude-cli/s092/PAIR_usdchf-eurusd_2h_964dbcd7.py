import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta_win": (30, 300, "int"),      # ventana de la regresión móvil (barras de 2h) para beta/alfa
    "z_win": (10, 100, "int"),         # ventana para media/desviación del residuo (z-score)
    "z_entry": (1.0, 3.5, "float"),    # umbral de entrada del z-score del residuo
    "z_exit": (0.0, 1.5, "float"),     # umbral de salida (reversión hacia la media)
    "hold_max": (10, 120, "int"),      # barras máximas en posición antes de forzar salida
}


def _compute_core(df_a, df_b, beta_win, z_win):
    """
    df_a = usdchf (pata A), df_b = eurusd (pata B).
    Calcula log-precios, beta/alfa de una regresión móvil de log_a sobre log_b
    (estimada SOLO con datos hasta la barra cerrada anterior, vía shift(1)),
    el residuo r_t con datos de la barra actual (ya cerrada) y su z-score.
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # La regresión se ajusta con series desplazadas una barra: beta_t/alfa_t
    # solo usan información hasta t-1, evitando ajustar con la propia barra t.
    la_lag = log_a.shift(1)
    lb_lag = log_b.shift(1)

    mean_y = la_lag.rolling(beta_win).mean()
    mean_x = lb_lag.rolling(beta_win).mean()
    cov_xy = la_lag.rolling(beta_win).cov(lb_lag)
    var_x = lb_lag.rolling(beta_win).var()

    beta = cov_xy / var_x
    alpha = mean_y - beta * mean_x

    # Residuo de la barra actual (ya cerrada), usando beta/alfa estimados sin fuga.
    residual = log_a - beta * log_b - alpha

    resid_mean = residual.rolling(z_win).mean()
    resid_std = residual.rolling(z_win).std()
    z = (residual - resid_mean) / resid_std

    # Mediana de la desviación del residuo sobre una ventana más larga (z_win*4),
    # usada como filtro de amplitud mínima. Ventana hacia atrás, sin datos futuros.
    std_median = resid_std.rolling(z_win * 4).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["alpha"] = alpha
    out["residual"] = residual
    out["resid_mean"] = resid_mean
    out["resid_std"] = resid_std
    out["z"] = z
    out["std_median"] = std_median
    out["amplitude_ok"] = resid_std > std_median
    return out


def indicators(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    core = _compute_core(df_a, df_b, beta_win, z_win)
    core["z_entry_upper"] = z_entry
    core["z_entry_lower"] = -z_entry
    core["z_exit_upper"] = z_exit
    core["z_exit_lower"] = -z_exit
    return core


def generate_signals(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    core = _compute_core(df_a, df_b, beta_win, z_win)

    z = core["z"]
    amplitude_ok = core["amplitude_ok"].fillna(False)

    valid = z.notna() & core["resid_std"].notna() & core["std_median"].notna()

    long_cond = valid & amplitude_ok & (z < -z_entry)
    short_cond = valid & amplitude_ok & (z > z_entry)
    exit_cond = valid & (z.abs() < z_exit)

    n = len(df_a.index)
    z_vals = z.to_numpy()
    long_arr = long_cond.to_numpy()
    short_arr = short_cond.to_numpy()
    exit_arr = exit_cond.to_numpy()
    valid_arr = valid.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_held = 0

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 0:
            if long_arr[i]:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif short_arr[i]:
                entries_short[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            force_exit = bars_held >= hold_max
            if position == 1:
                if exit_arr[i] or force_exit:
                    exits_long[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if exit_arr[i] or force_exit:
                    exits_short[i] = True
                    position = 0
                    bars_held = 0

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )