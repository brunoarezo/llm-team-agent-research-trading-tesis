import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_win": (30, 150, "int"),
    "z_win": (20, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _log_spread_and_beta(df_a, df_b, beta_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov_ab = log_a.rolling(beta_win).cov(log_b)
    var_b = log_b.rolling(beta_win).var()
    beta = cov_ab / var_b

    spread = log_a - beta * log_b
    return spread, beta


def indicators(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    idx = df_a.index

    spread, beta = _log_spread_and_beta(df_a, df_b, beta_win)

    mean_s = spread.rolling(z_win).mean()
    std_s = spread.rolling(z_win).std()
    z = (spread - mean_s) / std_s

    disp_win = 4 * z_win
    disp_rank = std_s.rolling(disp_win).apply(
        lambda x: (x[:-1] <= x[-1]).mean() if len(x) > 1 else np.nan,
        raw=True,
    )

    out = pd.DataFrame(index=idx)
    out["beta"] = beta
    out["spread"] = spread
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["zscore"] = z
    out["dispersion_percentile"] = disp_rank
    return out


def generate_signals(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_win, z_win, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    disp = ind["dispersion_percentile"]

    idx = df_a.index
    n = len(idx)

    valid = z.notna() & disp.notna()
    dispersion_ok = disp <= 0.80

    raw_long_entry = (z < -z_entry) & dispersion_ok & valid
    raw_short_entry = (z > z_entry) & dispersion_ok & valid
    exit_zone = (z.abs() < z_exit) & z.notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    disp_vals = disp.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    exit_vals = exit_zone.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z_i = z_vals[i]
        has_z = not np.isnan(z_i) if z_i is not None else False

        if position == 0:
            if raw_long_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = False
            if has_z and exit_vals[i]:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True

            if should_exit:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto