import pandas as pd
import numpy as np
import math

# ============================================================
# Estrategia: reversión del spread gbpusd - eurusd (2h)
#   spread[t]  = log(close_gbpusd[t]) - log(close_eurusd[t])
#   sma[t]     = SMA(spread, media_n)[t]
#   banda[t]   = k_banda * STD(diff(spread), vol_n)[t] * sqrt(media_n)
#
#   Largo del spread  (comprar gbpusd / vender eurusd) cuando el spread
#   está "barato": spread[t] - sma[t] < -banda[t]
#   Corto del spread  (vender gbpusd / comprar eurusd) cuando el spread
#   está "caro":   spread[t] - sma[t] > +banda[t]
#
#   Salida: el spread vuelve a cruzar su media móvil, o se agota
#   hold_max barras desde la entrada.
# ============================================================

PARAM_SPACE = {
    "media_n": (10, 80, "int"),     # ventana de la media móvil del spread
    "vol_n": (10, 80, "int"),       # ventana de la volatilidad del spread (para la banda)
    "k_banda": (0.5, 3.0, "float"), # ancho de la banda adaptativa (en desviaciones)
    "hold_max": (5, 60, "int"),     # máximo de barras en posición
}


def indicators(df_a, df_b, media_n, vol_n, k_banda, hold_max):
    # df_a = gbpusd, df_b = eurusd (mismo índice temporal)
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    sma_spread = spread.rolling(window=media_n, min_periods=media_n).mean()

    diff_spread = spread.diff()
    std_diff = diff_spread.rolling(window=vol_n, min_periods=vol_n).std()

    banda = k_banda * std_diff * math.sqrt(media_n)

    dist = spread - sma_spread
    upper = sma_spread + banda
    lower = sma_spread - banda

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["sma_spread"] = sma_spread
    out["std_diff"] = std_diff
    out["banda"] = banda
    out["dist"] = dist
    out["upper"] = upper
    out["lower"] = lower
    return out


def generate_signals(df_a, df_b, media_n, vol_n, k_banda, hold_max):
    ind = indicators(df_a, df_b, media_n, vol_n, k_banda, hold_max)

    spread = ind["spread"]
    sma_spread = ind["sma_spread"]
    banda = ind["banda"]

    # Condiciones "en frío" (sin gestión de estado todavía).
    cond_long = (spread - sma_spread) < (-banda)
    cond_short = (spread - sma_spread) > banda

    spread_prev = spread.shift(1)
    sma_prev = sma_spread.shift(1)

    # Cruce del spread con su media móvil (usa solo barra actual y anterior).
    cross_up = (spread_prev < sma_prev) & (spread >= sma_spread)
    cross_down = (spread_prev > sma_prev) & (spread <= sma_spread)

    valid = (~sma_spread.isna()) & (~banda.isna())

    cond_long = (cond_long & valid).fillna(False).to_numpy()
    cond_short = (cond_short & valid).fillna(False).to_numpy()
    cross_up = (cross_up & valid).fillna(False).to_numpy()
    cross_down = (cross_down & valid).fillna(False).to_numpy()

    n = len(spread)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    bars_in_position = 0

    for i in range(n):
        if position == 0:
            if cond_long[i]:
                position = 1
                bars_in_position = 0
                entries_long[i] = True
            elif cond_short[i]:
                position = -1
                bars_in_position = 0
                entries_short[i] = True
        elif position == 1:
            bars_in_position += 1
            if cross_up[i] or bars_in_position >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if cross_down[i] or bars_in_position >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_position = 0

    idx = spread.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto