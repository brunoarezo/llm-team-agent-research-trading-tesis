import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (200, 800, "int"),
    "z_n": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _rolling_beta(log_a, log_b, beta_n):
    # beta rodante de log_a (xagusd) sobre log_b (xauusd) usando covarianza/varianza
    mean_a = log_a.rolling(beta_n).mean()
    mean_b = log_b.rolling(beta_n).mean()
    cov = (log_a * log_b).rolling(beta_n).mean() - mean_a * mean_b
    var_b = (log_b * log_b).rolling(beta_n).mean() - mean_b * mean_b
    beta = cov / var_b.replace(0.0, np.nan)
    return beta


def indicators(df_a, df_b, beta_n, z_n, z_entry, hold_max):
    # df_a = xagusd, df_b = xauusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    beta = _rolling_beta(log_a, log_b, beta_n)

    residuo = log_a - beta * log_b

    media_r = residuo.rolling(z_n).mean()
    std_r = residuo.rolling(z_n).std()
    z = (residuo - media_r) / std_r.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["residuo"] = residuo
    out["media_residuo"] = media_r
    out["std_residuo"] = std_r
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entry, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entry, hold_max)
    z = ind["zscore"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev = np.roll(z_vals, 1)
    z_prev[0] = np.nan

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zp = z_prev[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cruce_cero = False
            if not np.isnan(zp):
                if position == 1 and (zp < 0 and zi >= 0):
                    cruce_cero = True
                elif position == -1 and (zp > 0 and zi <= 0):
                    cruce_cero = True

            tiempo_agotado = bars_in_pos >= hold_max

            if cruce_cero or tiempo_agotado:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto