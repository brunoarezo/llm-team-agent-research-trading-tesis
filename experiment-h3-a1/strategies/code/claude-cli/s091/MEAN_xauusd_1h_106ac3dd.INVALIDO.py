import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_n": (50, 300, "int"),
    "drop_n": (3, 20, "int"),
    "k_drop": (1.0, 4.0, "float"),
    "reversion_k": (0.3, 2.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, trend_n, drop_n, k_drop, reversion_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retornos logarítmicos y su volatilidad, medida sobre la misma ventana
    # que se usa para detectar la caída (drop_n): así drop_n influye tanto
    # en el horizonte de la caída como en la escala con la que se normaliza.
    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(drop_n).std()

    # Caída normalizada por volatilidad propia (en "sigmas"), sobre drop_n barras.
    drop = (close - close.shift(drop_n)) / (sigma * math.sqrt(drop_n))

    # Media larga que define la tendencia estructural.
    sma_trend = close.rolling(trend_n).mean()

    # Posición del cierre dentro del rango de la barra: mide si el bloque
    # vendedor ya fue absorbido (cierre lejos del mínimo) o si sigue en caída libre.
    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(
        {
            "sigma": sigma,
            "drop": drop,
            "sma_trend": sma_trend,
            "close_pos": close_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, drop_n, k_drop, reversion_k, hold_max):
    ind = indicators(df, trend_n, drop_n, k_drop, reversion_k, hold_max)

    close = df["close"]
    sigma = ind["sigma"]
    drop = ind["drop"]
    sma_trend = ind["sma_trend"]
    close_pos = ind["close_pos"]

    valid = drop.notna() & sma_trend.notna() & close_pos.notna()

    cond_trend = close > sma_trend
    cond_drop = drop < -k_drop
    cond_absorption = close_pos > 0.25

    raw_entry = cond_trend & cond_drop & cond_absorption & valid

    n = len(df)
    close_vals = close.values
    sma_vals = sma_trend.values
    sigma_vals = sigma.values
    raw_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    target = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]

            hit_target = c > target
            sma_i = sma_vals[i]
            broke_trend = (not np.isnan(sma_i)) and (c < sma_i)
            time_up = bars_held >= hold_max

            if hit_target or broke_trend or time_up:
                exits_arr[i] = True
                in_position = False
                target = np.nan
                bars_held = 0
        else:
            if raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                s = sigma_vals[i]
                if np.isnan(s):
                    s = 0.0
                target = close_vals[i] + reversion_k * s * math.sqrt(drop_n)

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits