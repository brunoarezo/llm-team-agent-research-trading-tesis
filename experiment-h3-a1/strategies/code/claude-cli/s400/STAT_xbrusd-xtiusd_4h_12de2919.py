import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 150, "int"),
    "z_entrada": (1.2, 3.2, "float"),
    "z_salida": (0.0, 0.6, "float"),
    "hold_max": (4, 30, "int"),
}


def _zscore(df_a, df_b, ma_len):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = (log_a - log_b).dropna()

    mu = s.rolling(window=ma_len, min_periods=ma_len).mean().shift(1)
    sigma = s.rolling(window=ma_len, min_periods=ma_len).std(ddof=0).shift(1)

    z = (s - mu) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    sigma_quantile = sigma.rolling(window=120, min_periods=120).quantile(0.9).shift(1)

    return s, mu, sigma, z, sigma_quantile


def indicators(df_a, df_b, ma_len, z_entrada, z_salida, hold_max):
    s, mu, sigma, z, sigma_quantile = _zscore(df_a, df_b, ma_len)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = mu
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_q90"] = sigma_quantile
    out["vol_filtro_ok"] = sigma <= sigma_quantile

    return out


def generate_signals(df_a, df_b, ma_len, z_entrada, z_salida, hold_max):
    s, mu, sigma, z, sigma_quantile = _zscore(df_a, df_b, ma_len)

    idx = s.index
    z = z.reindex(idx)
    sigma = sigma.reindex(idx)
    sigma_quantile = sigma_quantile.reindex(idx)

    vol_ok = (sigma <= sigma_quantile) & sigma.notna() & sigma_quantile.notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = z.notna()

    cruda_entrada_largo = (z < -z_entrada) & z_valid & vol_ok
    cruda_entrada_corto = (z > z_entrada) & z_valid & vol_ok

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    entry_long_vals = cruda_entrada_largo.values
    entry_short_vals = cruda_entrada_corto.values

    out_long = np.zeros(len(idx), dtype=bool)
    out_short = np.zeros(len(idx), dtype=bool)
    exit_long = np.zeros(len(idx), dtype=bool)
    exit_short = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]

        if position == 1:
            barras_en_posicion += 1
            converged = (not np.isnan(zi)) and (zi >= -z_salida)
            timed_out = barras_en_posicion >= hold_max
            if converged or timed_out:
                exit_long[i] = True
                position = 0
                barras_en_posicion = 0
        elif position == -1:
            barras_en_posicion += 1
            converged = (not np.isnan(zi)) and (zi <= z_salida)
            timed_out = barras_en_posicion >= hold_max
            if converged or timed_out:
                exit_short[i] = True
                position = 0
                barras_en_posicion = 0

        if position == 0:
            if entry_long_vals[i]:
                out_long[i] = True
                position = 1
                barras_en_posicion = 0
            elif entry_short_vals[i]:
                out_short[i] = True
                position = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(out_long, index=idx)
    entradas_corto = pd.Series(out_short, index=idx)
    salidas_largo = pd.Series(exit_long, index=idx)
    salidas_corto = pd.Series(exit_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto