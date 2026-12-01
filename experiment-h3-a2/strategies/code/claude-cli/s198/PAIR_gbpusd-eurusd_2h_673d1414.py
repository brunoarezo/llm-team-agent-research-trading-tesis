import numpy as np
import pandas as pd

# df_a = gbpusd, df_b = eurusd (orden dado en "Instrumentos")
# Largo del spread = comprar gbpusd (A) y vender eurusd (B)

PARAM_SPACE = {
    "beta_n": (20, 120, "int"),
    "z_n": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _calc(df_a, df_b, beta_n, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov_ab = log_a.rolling(beta_n).cov(log_b)
    var_b = log_b.rolling(beta_n).var()
    beta = cov_ab / var_b

    mean_a = log_a.rolling(beta_n).mean()
    mean_b = log_b.rolling(beta_n).mean()
    intercept = mean_a - beta * mean_b

    residual = log_a - beta * log_b - intercept

    mean_r = residual.rolling(z_n).mean()
    std_r = residual.rolling(z_n).std()
    std_r_safe = std_r.replace(0.0, np.nan)
    z = (residual - mean_r) / std_r_safe

    vol_avg = df_a["volume"].rolling(z_n).mean()
    vol_filter = df_a["volume"] > vol_avg

    return beta, intercept, residual, mean_r, std_r, z, vol_avg, vol_filter


def indicators(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max):
    beta, intercept, residual, mean_r, std_r, z, vol_avg, vol_filter = _calc(
        df_a, df_b, beta_n, z_n
    )
    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["intercept"] = intercept
    out["residual"] = residual
    out["residual_mean"] = mean_r
    out["residual_std"] = std_r
    out["z"] = z
    out["volume_avg"] = vol_avg
    out["volume_filter"] = vol_filter.astype(float)
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_in, z_out, hold_max):
    beta, intercept, residual, mean_r, std_r, z, vol_avg, vol_filter = _calc(
        df_a, df_b, beta_n, z_n
    )

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filt_vals = vol_filter.to_numpy()

    position = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        fi = bool(filt_vals[i])

        if position == 0:
            if zi < -z_in and fi:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif zi > z_in and fi:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if abs(zi) < z_out or zi > 0.0 or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if abs(zi) < z_out or zi < 0.0 or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short