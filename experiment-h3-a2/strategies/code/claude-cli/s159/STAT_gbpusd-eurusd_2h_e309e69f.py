import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Reversion del spread gbpusd-eurusd por z-score del residuo log (2h)
#
# s = log(close_gbpusd) - beta * log(close_eurusd)
# z = (s - media_movil(s, ventana_z)) / desviacion_movil(s, ventana_z)
#
# Largo el spread (comprar gbpusd, vender eurusd) cuando z cruza hacia abajo
# el umbral -z_entrada viniendo de un valor mayor (spread "barato").
# Corto el spread (vender gbpusd, comprar eurusd) cuando z cruza hacia arriba
# el umbral +z_entrada viniendo de un valor menor (spread "caro").
#
# Se cierra la posicion abierta cuando |z| cruza por debajo de z_salida, o
# cuando se cumplen hold_max barras desde la entrada, lo que ocurra primero.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "beta": (0.5, 2.0, "float"),
    "ventana_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, beta, ventana_z):
    # Alinea ambos marcos por fecha (interseccion, sin propagar hacia atras).
    close_a = df_a["close"]
    close_b = df_b["close"]
    common_index = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[common_index].sort_index()
    close_b = close_b.loc[common_index].sort_index()

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - beta * log_b

    media = spread.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = spread.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (spread - media) / desvio
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desvio, z


def indicators(df_a, df_b, beta, ventana_z, z_entrada, z_salida, hold_max):
    spread, media, desvio, z = _spread_zscore(df_a, df_b, beta, ventana_z)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "z": z,
            "umbral_entrada_sup": pd.Series(z_entrada, index=spread.index),
            "umbral_entrada_inf": pd.Series(-z_entrada, index=spread.index),
            "umbral_salida": pd.Series(z_salida, index=spread.index),
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, beta, ventana_z, z_entrada, z_salida, hold_max):
    spread, media, desvio, z = _spread_zscore(df_a, df_b, beta, ventana_z)

    idx = z.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    state = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(1, n):
        z_now = z_vals[i]
        z_prev = z_vals[i - 1]

        if np.isnan(z_now) or np.isnan(z_prev):
            continue

        if state == 0:
            cruza_abajo = (z_prev >= -z_entrada) and (z_now < -z_entrada)
            cruza_arriba = (z_prev <= z_entrada) and (z_now > z_entrada)

            if cruza_abajo:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif cruza_arriba:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cruza_a_neutro = (abs(z_prev) >= z_salida) and (abs(z_now) < z_salida)
            expiro = bars_in_pos >= hold_max

            if cruza_a_neutro or expiro:
                if state == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto