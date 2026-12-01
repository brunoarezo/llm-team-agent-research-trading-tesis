import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_win": (20, 200, "int"),
    "z_win": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 200, "int"),
}


def _rolling_beta_alpha(log_a, log_b, beta_win):
    # Regresion movil de log_b sobre log_a: log_b = alfa + beta*log_a + r
    # Usando formulas cerradas de OLS sobre ventana movil, sin usar datos futuros.
    mean_a = log_a.rolling(beta_win).mean()
    mean_b = log_b.rolling(beta_win).mean()
    cov_ab = (log_a * log_b).rolling(beta_win).mean() - mean_a * mean_b
    var_a = (log_a * log_a).rolling(beta_win).mean() - mean_a * mean_a
    beta = cov_ab / var_a.replace(0.0, np.nan)
    alpha = mean_b - beta * mean_a
    return alpha, beta


def indicators(df_a, df_b, beta_win, z_win, z_in, z_out, hold_max):
    # df_a = eurusd, df_b = gbpusd (segun orden de instrumentos: eurusd, gbpusd)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    alpha_raw, beta_raw = _rolling_beta_alpha(log_a, log_b, beta_win)

    # Los coeficientes se calculan con datos hasta la barra anterior (shift(1))
    # para que el residuo de la barra actual no use su propio dato en la regresion.
    alpha = alpha_raw.shift(1)
    beta = beta_raw.shift(1)

    residual = log_b - (alpha + beta * log_a)

    z_mean = residual.rolling(z_win).mean()
    z_std = residual.rolling(z_win).std()
    zscore = (residual - z_mean) / z_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_eurusd"] = log_a
    out["log_gbpusd"] = log_b
    out["alpha"] = alpha
    out["beta"] = beta
    out["residual"] = residual
    out["z_mean"] = z_mean
    out["z_std"] = z_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, beta_win, z_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, beta_win, z_win, z_in, z_out, hold_max)
    z = ind["zscore"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    valid = z.notna()
    z_vals = z.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if position == 0:
            if zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(zi) < z_out) or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short