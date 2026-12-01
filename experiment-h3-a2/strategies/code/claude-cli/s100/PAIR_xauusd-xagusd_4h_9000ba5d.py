import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 600, "int"),
    "banda_entrada": (1.0, 3.5, "float"),
    "banda_salida": (0.0, 1.5, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, banda_entrada, banda_salida, hold_max):
    # Log-ratio del par (oro/plata) y su z-score sobre una ventana larga,
    # calculado solo con información hasta la barra actual (rolling causal).
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    sigma = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    zscore = (log_ratio - media) / sigma

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "sigma": sigma,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, banda_entrada, banda_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, banda_entrada, banda_salida, hold_max)
    z = ind["zscore"]
    n = len(z)

    z_prev = z.shift(1)
    # Solo se dispara si el z-score CRUZA la banda viniendo de dentro,
    # para no acumular señales sobre una deriva sostenida.
    cross_down = (z_prev > -banda_entrada) & (z <= -banda_entrada)
    cross_up = (z_prev < banda_entrada) & (z >= banda_entrada)

    z_vals = z.to_numpy()
    valid_vals = (~z.isna()).to_numpy()
    cross_down_vals = cross_down.fillna(False).to_numpy()
    cross_up_vals = cross_up.fillna(False).to_numpy()

    el = np.zeros(n, dtype=bool)  # entradas_largo (spread barato: XAU caro/plata barata -> largo XAU, corto XAG)
    xl = np.zeros(n, dtype=bool)  # salidas_largo
    es = np.zeros(n, dtype=bool)  # entradas_corto
    xs = np.zeros(n, dtype=bool)  # salidas_corto

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue
        zi = z_vals[i]

        if position == 0:
            if cross_down_vals[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif cross_up_vals[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -banda_salida or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= banda_salida or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(xl, index=z.index)
    entradas_corto = pd.Series(es, index=z.index)
    salidas_corto = pd.Series(xs, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto