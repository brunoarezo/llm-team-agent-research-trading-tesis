import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    """
    df_a = gbpusd, df_b = eurusd (orden de 'Instrumentos: gbpusd, eurusd').
    Spread = log(gbpusd) - beta_fija * log(eurusd), con beta_fija = 1.
    z-score calculado únicamente con barras cerradas (rolling con min_periods
    completo, sin mirar hacia adelante).
    """
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, hold_max)
    z = ind["z"].to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            continue

        if position == 0:
            # Spread barato -> largo gbpusd / corto eurusd
            if zi < -z_entry:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            # Spread caro -> corto gbpusd / largo eurusd
            elif zi > z_entry:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            reverted = zi > -z_exit        # |z| cruzó por debajo de z_exit
            blown = zi < -z_stop           # dislocación que no revierte
            timed_out = bars_in_pos >= hold_max
            if reverted or blown or timed_out:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            reverted = zi < z_exit
            blown = zi > z_stop
            timed_out = bars_in_pos >= hold_max
            if reverted or blown or timed_out:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto