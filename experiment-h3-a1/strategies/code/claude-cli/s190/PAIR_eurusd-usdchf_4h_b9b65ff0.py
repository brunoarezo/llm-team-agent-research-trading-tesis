"""
Reversión del spread eurusd-usdchf invertido por z-score en 4h.

Comprar eurusd y vender usdchf en el mismo nocional equivale, en logaritmos,
a una posición larga en el residuo euro-franco (el dólar se cancela entre
las dos patas): s_t = log(close_eurusd) + log(close_usdchf).

Ese residuo está anclado por una fricción estructural real: el SNB
interviene contra la apreciación del franco, lo que impone un suelo blando
al cruce eurchf implícito. A 4h, con una ventana larga (n~150), ese ancla
domina sobre el ruido intradía, y las dislocaciones del z-score del spread
tienden a revertir con más fiabilidad que en un cruce sin ese participante
estructural.

Se opera el z-score del spread contra su propia media y desviación móviles:
  z_t < -entry_z  -> spread barato -> largo el spread (comprar eurusd, vender usdchf)
  z_t > +entry_z  -> spread caro   -> corto el spread (vender eurusd, comprar usdchf)
Se cierra cuando |z_t| < exit_z o tras hold_max barras desde la entrada,
lo que ocurra antes. Todo el cálculo usa únicamente datos hasta la barra
actual (rolling con min_periods=ventana, sin desplazamientos futuros).
"""

import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (50, 300, "int"),
    "entry_z": (0.5, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # s_t: suma de logs = residuo euro-franco implícito (eurusd largo, usdchf corto)
    spread = log_a + log_b

    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)

    zscore = (spread - spread_mean) / spread_std_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    # Estado interno: solo depende de barras ya observadas (causal).
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z.iloc[i]
        if pd.isna(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0

        elif position == 1:
            bars_in_position += 1
            if abs(zi) < exit_z or bars_in_position >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if abs(zi) < exit_z or bars_in_position >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short