import pandas as pd
import numpy as np


PARAM_SPACE = {
    "beta_n": (10, 80, "int"),       # ventana de la beta rodante audusd~eurusd
    "z_n": (10, 60, "int"),          # ventana del z-score del residuo (y de su filtro de dispersión)
    "z_entrada": (1.0, 3.0, "float"),   # umbral de z para abrir spread
    "z_salida": (0.0, 1.5, "float"),    # umbral de z para cerrar por reversión
    "hold_max": (6, 30, "int"),      # barras de 4h máximas en posición
}


def indicators(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Beta rodante de audusd (a) sobre eurusd (b): cov(a,b)/var(b) en ventana causal.
    cov_ab = log_a.rolling(beta_n).cov(log_b)
    var_b = log_b.rolling(beta_n).var()
    beta = cov_ab / var_b

    # Residuo del spread: log(audusd) - beta * log(eurusd)
    resid = log_a - beta * log_b

    mean_resid = resid.rolling(z_n).mean()
    std_resid = resid.rolling(z_n).std()
    z = (resid - mean_resid) / std_resid

    # Filtro de dispersión: la volatilidad reciente del residuo frente a su
    # propia mediana histórica (4*z_n barras), todo con datos ya cerrados.
    disp_window = 4 * z_n
    median_std = std_resid.rolling(disp_window).median()

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["resid"] = resid
    out["mean_resid"] = mean_resid
    out["std_resid"] = std_resid
    out["z"] = z
    out["median_std"] = median_std
    out["disp_ok"] = std_resid > median_std
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max)
    z = ind["z"]
    disp_ok = ind["disp_ok"]

    # Condiciones "crudas": spread barato -> largo, spread caro -> corto.
    # Son mutuamente excluyentes porque z_entrada > 0.
    cond_largo = (z < -z_entrada) & disp_ok
    cond_corto = (z > z_entrada) & disp_ok

    idx = df_a.index
    n = len(idx)
    z_arr = z.to_numpy()
    cond_largo_arr = cond_largo.to_numpy()
    cond_corto_arr = cond_corto.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        z_i = z_arr[i]
        if position == 0:
            if cond_largo_arr[i]:
                position = 1
                entry_bar = i
                entradas_largo[i] = True
            elif cond_corto_arr[i]:
                position = -1
                entry_bar = i
                entradas_corto[i] = True
        else:
            if np.isnan(z_i):
                continue
            bars_held = i - entry_bar
            revertido = abs(z_i) < z_salida
            agotado = bars_held >= hold_max
            if position == 1 and (revertido or agotado):
                salidas_largo[i] = True
                position = 0
                entry_bar = -1
            elif position == -1 and (revertido or agotado):
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto