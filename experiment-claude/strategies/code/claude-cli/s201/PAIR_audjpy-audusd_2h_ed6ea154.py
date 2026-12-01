import pandas as pd
import numpy as np

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max):
    # df_a = audjpy, df_b = audusd (AUD es el numerador común de ambas patas)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Beta rodante de audjpy contra audusd por regresión de ventana beta_n,
    # usando solo información de barras cerradas hasta t (ventana rolling inclusiva de t).
    mean_a = log_a.rolling(beta_n).mean()
    mean_b = log_b.rolling(beta_n).mean()
    cov_ab = (log_a * log_b).rolling(beta_n).mean() - mean_a * mean_b
    var_b = (log_b * log_b).rolling(beta_n).mean() - mean_b * mean_b

    beta = cov_ab / var_b
    alpha = mean_a - beta * mean_b

    # Residuo: log(audjpy) - beta*log(audusd) - alfa
    resid = log_a - beta * log_b - alpha

    mean_resid = resid.rolling(z_n).mean()
    std_resid = resid.rolling(z_n).std(ddof=0)

    eps = 1e-12
    valid = std_resid > eps

    z = (resid - mean_resid) / std_resid.where(valid)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["alpha"] = alpha
    out["resid"] = resid
    out["mean_resid"] = mean_resid
    out["std_resid"] = std_resid
    out["z"] = z
    out["valid"] = valid.fillna(False)
    out["z_entrada"] = float(z_entrada)
    out["z_salida"] = float(z_salida)
    out["hold_max"] = int(hold_max)
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entrada, z_salida, hold_max)

    z_vals = ind["z"].to_numpy()
    valid_vals = ind["valid"].to_numpy()
    n = len(df_a)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread (compra A / vende B), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if (not vi) or np.isnan(zi):
            # Ventana degenerada: no se puede evaluar el z-score en esta barra.
            # Si hay posición abierta, solo se permite el cierre por tiempo máximo.
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if position == 1:
                        salidas_largo[i] = True
                    else:
                        salidas_corto[i] = True
                    position = 0
                    bars_in_pos = 0
            continue

        if position == 0:
            if zi < -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if (abs(zi) < z_salida) or (bars_in_pos >= hold_max):
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )