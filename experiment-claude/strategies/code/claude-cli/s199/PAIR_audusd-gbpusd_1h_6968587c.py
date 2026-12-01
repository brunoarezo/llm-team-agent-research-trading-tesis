import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_beta": (20, 200, "int"),
    "ventana_z": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "ventana_rango": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana_beta, ventana_z, umbral_entrada, umbral_salida, ventana_rango):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    cov_ab = log_a.rolling(ventana_beta).cov(log_b)
    var_b = log_b.rolling(ventana_beta).var()
    beta = cov_ab / var_b.replace(0.0, np.nan)

    residual = log_a - beta * log_b
    residual_mean = residual.rolling(ventana_z).mean()
    residual_std = residual.rolling(ventana_z).std()
    z = (residual - residual_mean) / residual_std.replace(0.0, np.nan)

    prev_close_a = a["close"].shift(1)
    tr = pd.concat(
        [
            a["high"] - a["low"],
            (a["high"] - prev_close_a).abs(),
            (a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)

    ventana_rango_larga = ventana_rango * 4
    tr_corto = tr.rolling(ventana_rango).mean()
    tr_largo = tr.rolling(ventana_rango_larga).mean()
    expansion = (tr_corto > tr_largo).fillna(False)

    raw_barato = ((z < -umbral_entrada) & expansion).fillna(False)
    raw_caro = ((z > umbral_entrada) & expansion).fillna(False)
    raw_salida_z = (z.abs() < umbral_salida).fillna(False)

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["residual"] = residual
    out["residual_mean"] = residual_mean
    out["residual_std"] = residual_std
    out["z"] = z
    out["tr_corto"] = tr_corto
    out["tr_largo"] = tr_largo
    out["expansion"] = expansion
    out["raw_barato"] = raw_barato
    out["raw_caro"] = raw_caro
    out["raw_salida_z"] = raw_salida_z
    return out


def generate_signals(df_a, df_b, ventana_beta, ventana_z, umbral_entrada, umbral_salida, ventana_rango):
    ind = indicators(df_a, df_b, ventana_beta, ventana_z, umbral_entrada, umbral_salida, ventana_rango)

    raw_barato = ind["raw_barato"].to_numpy()
    raw_caro = ind["raw_caro"].to_numpy()
    raw_salida_z = ind["raw_salida_z"].to_numpy()

    n = len(ind)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    hold_max = max(ventana_z * 3, ventana_rango * 4)

    posicion = 0
    barras_en_trade = 0

    for i in range(n):
        if posicion == 0:
            if raw_barato[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_trade = 0
            elif raw_caro[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_trade = 0
        else:
            barras_en_trade += 1
            debe_salir = raw_salida_z[i] or barras_en_trade >= hold_max
            if debe_salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=ind.index)
    salidas_largo = pd.Series(salidas_largo, index=ind.index)
    entradas_corto = pd.Series(entradas_corto, index=ind.index)
    salidas_corto = pd.Series(salidas_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto