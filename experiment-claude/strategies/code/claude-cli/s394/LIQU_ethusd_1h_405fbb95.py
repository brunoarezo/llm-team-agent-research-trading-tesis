import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_dist": (20, 300, "int"),
    "percentil_rango": (0.80, 0.99, "float"),
    "umbral_caida": (0.002, 0.03, "float"),
    "fraccion_retroceso": (0.1, 0.9, "float"),
    "hold_max": (2, 48, "int"),
}


def indicators(df, ventana_dist, percentil_rango, umbral_caida, fraccion_retroceso, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low) / close
    ret = close / open_ - 1.0

    # Cuantil del rango sobre la ventana reciente, sin incluir la barra actual
    rng_prev = rng.shift(1)
    q_rango = rng_prev.rolling(ventana_dist, min_periods=ventana_dist).quantile(percentil_rango)

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["ret"] = ret
    out["q_rango"] = q_rango
    out["rng_excede_q"] = (rng > q_rango).astype(float)
    out["caida_fuerte"] = (ret < -umbral_caida).astype(float)
    return out


def generate_signals(df, ventana_dist, percentil_rango, umbral_caida, fraccion_retroceso, hold_max):
    ind = indicators(df, ventana_dist, percentil_rango, umbral_caida, fraccion_retroceso, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = ind["rng"]
    ret = ind["ret"]
    q_rango = ind["q_rango"]

    entry_cond = (rng > q_rango) & (ret < -umbral_caida) & q_rango.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    entry_low = np.nan
    entry_high = np.nan
    target = np.nan

    low_arr = low.values
    high_arr = high.values
    close_arr = close.values
    entry_cond_arr = entry_cond.values

    for i in range(n):
        if not in_pos:
            if entry_cond_arr[i]:
                # Entrada confirmada con la barra ya cerrada i (desplazada de facto
                # porque la señal solo usa datos hasta el cierre de i)
                in_pos = True
                entry_idx = i
                entry_low = low_arr[i]
                entry_high = high_arr[i]
                bar_range = entry_high - entry_low
                target = entry_low + fraccion_retroceso * bar_range
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            hit_target = close_arr[i] >= target
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1

    return entries, exits