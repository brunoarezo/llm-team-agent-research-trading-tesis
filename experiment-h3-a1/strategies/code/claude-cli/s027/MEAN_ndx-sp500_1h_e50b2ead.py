import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "max_barras": (10, 80, "int"),
    "z_stop": (2.0, 5.0, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, max_barras, z_stop):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / sigma

    # Percentil 20 histórico de la volatilidad del spread, calculado de forma
    # expansiva (solo con información pasada, nunca hacia adelante).
    sigma_p20 = sigma.expanding(min_periods=ventana).quantile(0.20)

    df = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_media": media,
            "spread_sigma": sigma,
            "z": z,
            "sigma_p20": sigma_p20,
        },
        index=idx,
    )
    return df


def generate_signals(df_a, df_b, ventana, z_in, z_out, max_barras, z_stop):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, max_barras, z_stop)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    sigma = ind["spread_sigma"].to_numpy()
    sigma_p20 = ind["sigma_p20"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0          # 0 = plano, 1 = largo el spread (largo A / corto B), -1 = corto el spread
    entry_bar = -1

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if pos == 0:
            spread_vivo = (
                not np.isnan(sigma[i])
                and not np.isnan(sigma_p20[i])
                and sigma[i] > sigma_p20[i]
            )
            if spread_vivo and zi < -z_in:
                pos = 1
                entry_bar = i
                entradas_largo[i] = True
            elif spread_vivo and zi > z_in:
                pos = -1
                entry_bar = i
                entradas_corto[i] = True

        elif pos == 1:
            barras_en_pos = i - entry_bar
            if (zi > -z_out) or (zi < -z_stop) or (barras_en_pos >= max_barras):
                salidas_largo[i] = True
                pos = 0
                entry_bar = -1

        elif pos == -1:
            barras_en_pos = i - entry_bar
            if (zi < z_out) or (zi > z_stop) or (barras_en_pos >= max_barras):
                salidas_corto[i] = True
                pos = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto