import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (0.8, 2.5, "float"),
    "asym_mult": (1.1, 3.0, "float"),
    "n_hold": (4, 30, "int"),
    "z_stop": (2.0, 4.5, "float"),
}


def indicators(df_a, df_b, ventana, z_in, asym_mult, n_hold, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a - log_b

    media = s.rolling(ventana, min_periods=ventana).mean()
    sigma = s.rolling(ventana, min_periods=ventana).std()

    z = (s - media) / sigma

    ret_a = close_a.pct_change().abs()
    ret_b = close_b.pct_change().abs()

    # condicion de atribucion: el movimiento de la barra de senal
    # debe venir predominantemente de la plata (df_b), no del oro (df_a)
    atribuido_a_b = ret_b >= (asym_mult * ret_a)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["atribuido_a_b"] = atribuido_a_b
    return out


def generate_signals(df_a, df_b, ventana, z_in, asym_mult, n_hold, z_stop):
    ind = indicators(df_a, df_b, ventana, z_in, asym_mult, n_hold, z_stop)
    z = ind["z"]
    atribuido_a_b = ind["atribuido_a_b"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    atrib_vals = atribuido_a_b.to_numpy()
    valid = ~np.isnan(z_vals)

    entrada_largo_np = np.zeros(n, dtype=bool)
    salida_largo_np = np.zeros(n, dtype=bool)
    entrada_corto_np = np.zeros(n, dtype=bool)
    salida_corto_np = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            # spread barato: largo xauusd / corto xagusd
            if zi < -z_in and atrib_vals[i]:
                entrada_largo_np[i] = True
                posicion = 1
                barras_en_pos = 0
            # spread caro: corto xauusd / largo xagusd
            elif zi > z_in and atrib_vals[i]:
                entrada_corto_np[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < 0.35 or barras_en_pos >= n_hold or zi < -z_stop:
                salida_largo_np[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < 0.35 or barras_en_pos >= n_hold or zi > z_stop:
                salida_corto_np[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = entrada_largo_np
    salidas_largo[:] = salida_largo_np
    entradas_corto[:] = entrada_corto_np
    salidas_corto[:] = salida_corto_np

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto