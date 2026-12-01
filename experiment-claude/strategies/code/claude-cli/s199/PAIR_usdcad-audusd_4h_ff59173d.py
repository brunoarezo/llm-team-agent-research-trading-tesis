import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _rolling_beta(log_a, log_b, beta_n):
    mean_a = log_a.rolling(beta_n).mean()
    mean_b = log_b.rolling(beta_n).mean()
    cov = (log_a * log_b).rolling(beta_n).mean() - mean_a * mean_b
    var_b = (log_b * log_b).rolling(beta_n).mean() - mean_b * mean_b
    beta = cov / var_b.replace(0.0, np.nan)
    return beta


def indicators(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    beta = _rolling_beta(log_a, log_b, beta_n)
    residuo = log_a - beta * log_b

    media = residuo.rolling(z_n).mean()
    desv = residuo.rolling(z_n).std()
    z = (residuo - media) / desv.replace(0.0, np.nan)

    desv_mediana_larga = desv.rolling(z_n).median()
    dispersion_ancha = desv > desv_mediana_larga

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["residuo"] = residuo
    out["media_residuo"] = media
    out["desv_residuo"] = desv
    out["z"] = z
    out["desv_mediana_larga"] = desv_mediana_larga
    out["dispersion_ancha"] = dispersion_ancha
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max)
    idx = ind.index

    z = ind["z"]
    dispersion_ancha = ind["dispersion_ancha"].fillna(False)
    valid = z.notna()

    barato = valid & dispersion_ancha & (z < -z_entrada)
    caro = valid & dispersion_ancha & (z > z_entrada)
    reversion = valid & (z.abs() < z_salida)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values
    reversion_vals = reversion.values
    valid_vals = valid.values

    el = np.zeros(len(idx), dtype=bool)
    sl = np.zeros(len(idx), dtype=bool)
    ec = np.zeros(len(idx), dtype=bool)
    sc = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            if reversion_vals[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if reversion_vals[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto