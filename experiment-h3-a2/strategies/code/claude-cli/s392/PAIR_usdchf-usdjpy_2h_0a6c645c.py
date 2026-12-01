import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "cruces_min": (1, 10, "int"),
    "hold_max": (5, 60, "int"),
}


def _calc_core(df_a, df_b, z_ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=z_ventana, min_periods=z_ventana).mean()
    sigma = log_ratio.rolling(window=z_ventana, min_periods=z_ventana).std()
    z = (log_ratio - media) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    signo = np.sign(log_ratio - media)
    signo_prev = signo.shift(1)
    cruzo = (signo != signo_prev) & signo.notna() & signo_prev.notna() & (signo != 0)
    cruzo = cruzo.astype(float)
    cruces_count = cruzo.rolling(window=z_ventana, min_periods=z_ventana).sum()

    return log_ratio, media, sigma, z, cruces_count


def indicators(df_a, df_b, z_ventana, z_entrada, z_salida, cruces_min, hold_max):
    log_ratio, media, sigma, z, cruces_count = _calc_core(df_a, df_b, z_ventana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["cruces_count"] = cruces_count
    out["filtro_oscilante"] = cruces_count >= cruces_min
    out["umbral_entrada_largo"] = -z_entrada
    out["umbral_entrada_corto"] = z_entrada
    out["umbral_salida"] = z_salida
    return out


def generate_signals(df_a, df_b, z_ventana, z_entrada, z_salida, cruces_min, hold_max):
    log_ratio, media, sigma, z, cruces_count = _calc_core(df_a, df_b, z_ventana)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    cruces_vals = cruces_count.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ci = cruces_vals[i]

        if np.isnan(zi) or np.isnan(ci):
            continue

        filtro_ok = ci >= cruces_min

        if posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if zi < -z_entrada and filtro_ok:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada and filtro_ok:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto