import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_beta": (60, 300, "int"),
    "lookback_z": (20, 150, "int"),
    "entry_k": (1.0, 3.0, "float"),
    "max_hold": (5, 60, "int"),
    "vol_median_window": (200, 800, "int"),
}


def _rolling_beta(log_a, log_b, lookback_beta):
    # beta rodante de log_a sobre log_b (gbpusd ~ beta * eurusd), recalculada
    # cada 12 barras para no hacerla ruidosa; entre recálculos se mantiene
    # el último valor válido (ffill), sin usar nada del futuro.
    mean_a = log_a.rolling(lookback_beta).mean()
    mean_b = log_b.rolling(lookback_beta).mean()
    cov = (log_a * log_b).rolling(lookback_beta).mean() - mean_a * mean_b
    var_b = (log_b * log_b).rolling(lookback_beta).mean() - mean_b * mean_b
    beta_raw = cov / var_b.replace(0.0, np.nan)

    n = len(beta_raw)
    recalibrar = pd.Series(False, index=beta_raw.index)
    idx_recalc = np.arange(0, n, 12)
    recalibrar.iloc[idx_recalc] = True

    beta_sampled = beta_raw.where(recalibrar)
    beta = beta_sampled.ffill()
    return beta


def indicators(df_a, df_b, lookback_beta, lookback_z, entry_k, max_hold, vol_median_window):
    # df_a = gbpusd, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    beta = _rolling_beta(log_a, log_b, lookback_beta)

    # Todo se calcula con datos hasta la barra cerrada anterior: se usa
    # shift(1) sobre beta y sobre el residuo para evitar cualquier fuga.
    beta_lag = beta.shift(1)
    r = log_a - beta_lag * log_b

    mu = r.rolling(lookback_z).mean()
    sd = r.rolling(lookback_z).std()

    mu_lag = mu.shift(1)
    sd_lag = sd.shift(1)
    r_lag = r.shift(1)

    sd_median = sd_lag.rolling(vol_median_window).median()

    z = (r_lag - mu_lag) / sd_lag.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta_lag
    out["residuo"] = r_lag
    out["media_residuo"] = mu_lag
    out["sd_residuo"] = sd_lag
    out["sd_mediana"] = sd_median
    out["z_score"] = z
    out["vol_alta"] = sd_lag > sd_median
    return out


def generate_signals(df_a, df_b, lookback_beta, lookback_z, entry_k, max_hold, vol_median_window):
    ind = indicators(df_a, df_b, lookback_beta, lookback_z, entry_k, max_hold, vol_median_window)

    r = ind["residuo"]
    mu = ind["media_residuo"]
    sd = ind["sd_residuo"]
    vol_alta = ind["vol_alta"].fillna(False)

    valido = r.notna() & mu.notna() & sd.notna()

    barato = valido & vol_alta & (r < (mu - entry_k * sd))
    caro = valido & vol_alta & (r > (mu + entry_k * sd))

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    r_vals = r.values
    mu_vals = mu.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)
    entradas_largo_out = np.zeros(n, dtype=bool)
    entradas_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        cruce_media = (
            not np.isnan(r_vals[i]) and not np.isnan(mu_vals[i])
        )

        if en_largo:
            barras_en_pos += 1
            salida = False
            if cruce_media and r_vals[i] >= mu_vals[i]:
                salida = True
            elif barras_en_pos >= max_hold:
                salida = True
            if salida:
                salidas_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0

        elif en_corto:
            barras_en_pos += 1
            salida = False
            if cruce_media and r_vals[i] <= mu_vals[i]:
                salida = True
            elif barras_en_pos >= max_hold:
                salida = True
            if salida:
                salidas_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                entradas_largo_out[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                entradas_corto_out[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(entradas_largo_out, index=idx)
    salidas_largo_final = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto_final = pd.Series(entradas_corto_out, index=idx)
    salidas_corto_final = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final