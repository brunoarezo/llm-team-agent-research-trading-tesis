import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (30, 150, "int"),
    "z_n": (20, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _rolling_beta(log_a, log_b, beta_n):
    mean_a = log_a.rolling(beta_n).mean()
    mean_b = log_b.rolling(beta_n).mean()
    cov = (log_a * log_b).rolling(beta_n).mean() - mean_a * mean_b
    var_b = (log_b * log_b).rolling(beta_n).mean() - mean_b * mean_b
    beta = cov / var_b.replace(0.0, np.nan)
    return beta


def indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Beta rodante estimada solo con barras cerradas: se usa el valor
    # del periodo anterior para no mezclar la beta de la barra actual
    # (estimada con su propio cierre) con el residuo de esa misma barra.
    beta_raw = _rolling_beta(log_a, log_b, beta_n)
    beta = beta_raw.shift(1)

    residual = log_a - beta * log_b

    resid_mean = residual.rolling(z_n).mean()
    resid_std = residual.rolling(z_n).std()

    resid_demeaned = residual - resid_mean
    z = resid_demeaned / resid_std.replace(0.0, np.nan)

    # Dispersión reciente del residuo vs. su historial (percentil 30 en 500 barras)
    # para filtrar operar cuando el residuo está inerte.
    dispersion_rank = resid_std.rolling(500, min_periods=z_n).apply(
        lambda x: (x[-1] > np.nanpercentile(x[~np.isnan(x)], 30))
        if np.sum(~np.isnan(x)) > 0
        else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["residual"] = residual
    out["resid_mean"] = resid_mean
    out["resid_std"] = resid_std
    out["z"] = z
    out["dispersion_ok"] = dispersion_rank
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max)
    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"].fillna(0).astype(bool)

    valid = z.notna()

    raw_long_entry = (z < -z_entry) & dispersion_ok & valid
    raw_short_entry = (z > z_entry) & dispersion_ok & valid
    exit_condition = (z.abs() < z_exit) & valid

    n = len(df_a)
    long_entries = pd.Series(False, index=df_a.index)
    short_entries = pd.Series(False, index=df_a.index)
    long_exits = pd.Series(False, index=df_a.index)
    short_exits = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    raw_long_entry_vals = raw_long_entry.values
    raw_short_entry_vals = raw_short_entry.values
    exit_vals = exit_condition.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if raw_long_entry_vals[i] and not raw_short_entry_vals[i]:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry_vals[i] and not raw_long_entry_vals[i]:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits