import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (150, 700, "int"),
    "k_entrada": (1.0, 2.5, "float"),
    "k_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 120, "int"),
}


def _zscore(close, n_z):
    log_close = np.log(close)
    media = log_close.rolling(n_z).mean()
    sigma = log_close.rolling(n_z).std()
    return (log_close - media) / sigma, sigma


def indicators(df_a, df_b, n_z, k_entrada, k_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    z_a, _ = _zscore(close_a, n_z)
    z_b, _ = _zscore(close_b, n_z)

    spread = z_a - z_b
    spread_media = spread.rolling(n_z).mean()
    spread_sigma = spread.rolling(n_z).std()

    n_check = max(int(n_z // 3), 1)
    # signo del spread respecto a su media, para detectar cruces recientes
    signo = np.sign(spread - spread_media)
    signo_prev = signo.shift(1)
    cruce = (signo != signo_prev) & signo.notna() & signo_prev.notna()
    cruce_reciente = cruce.rolling(n_check).max().fillna(0).astype(bool)

    df = pd.DataFrame(index=idx)
    df["z_a"] = z_a
    df["z_b"] = z_b
    df["spread"] = spread
    df["spread_media"] = spread_media
    df["spread_sigma"] = spread_sigma
    df["cruce_reciente"] = cruce_reciente

    return df


def generate_signals(df_a, df_b, n_z, k_entrada, k_salida, hold_max):
    ind = indicators(df_a, df_b, n_z, k_entrada, k_salida, hold_max)

    spread = ind["spread"]
    spread_prev = spread.shift(1)
    sigma_valida = ind["spread_sigma"] > 0
    cruce_reciente = ind["cruce_reciente"]

    condicion_valida = sigma_valida & cruce_reciente & spread.notna() & spread_prev.notna()

    # cruce hacia abajo de -k_entrada: spread barato -> largo del spread (comprar A, vender B)
    cruza_abajo = (spread <= -k_entrada) & (spread_prev > -k_entrada)
    entradas_largo = condicion_valida & cruza_abajo

    # cruce hacia arriba de +k_entrada: spread caro -> corto del spread (vender A, comprar B)
    cruza_arriba = (spread >= k_entrada) & (spread_prev < k_entrada)
    entradas_corto = condicion_valida & cruza_arriba

    # por seguridad, exclusividad mutua (no deberían solaparse dado k_entrada > 0)
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    vuelta_anclaje = spread.abs() <= k_salida

    # salida por tiempo: cuenta barras desde la última entrada de cada lado
    n = len(spread)
    idx = spread.index

    barras_desde_entrada_largo = np.full(n, np.inf)
    barras_desde_entrada_corto = np.full(n, np.inf)

    contador_largo = np.inf
    contador_corto = np.inf
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()

    for i in range(n):
        if entradas_largo_arr[i]:
            contador_largo = 0
        elif np.isfinite(contador_largo):
            contador_largo += 1

        if entradas_corto_arr[i]:
            contador_corto = 0
        elif np.isfinite(contador_corto):
            contador_corto += 1

        barras_desde_entrada_largo[i] = contador_largo
        barras_desde_entrada_corto[i] = contador_corto

    corte_tiempo_largo = pd.Series(barras_desde_entrada_largo >= hold_max, index=idx)
    corte_tiempo_corto = pd.Series(barras_desde_entrada_corto >= hold_max, index=idx)

    salidas_largo = (vuelta_anclaje | corte_tiempo_largo) & spread.notna()
    salidas_corto = (vuelta_anclaje | corte_tiempo_corto) & spread.notna()

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto