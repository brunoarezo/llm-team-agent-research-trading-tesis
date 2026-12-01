import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_sigma": (1.0, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "min_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, k_sigma, vol_n, min_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    returns = close.pct_change()

    # Desviación estándar de retornos calculada SOLO con barras previas
    # (excluye el retorno de la barra actual para no auto-inflar el umbral).
    roll_std = returns.shift(1).rolling(vol_n, min_periods=vol_n).std()

    # Mediana de volumen de tics de las vol_n barras previas (sin la actual).
    roll_vol_median = volume.shift(1).rolling(vol_n, min_periods=vol_n).median()

    # Mínimo de cierre de las min_n barras previas (sin la actual).
    roll_min_close = close.shift(1).rolling(min_n, min_periods=min_n).min()

    # Media móvil simple de min_n barras (incluye la actual: es el nivel de
    # recuperación evaluado sobre la barra ya cerrada).
    sma_min_n = close.rolling(min_n, min_periods=min_n).mean()

    out = pd.DataFrame(
        {
            "returns": returns,
            "roll_std": roll_std,
            "roll_vol_median": roll_vol_median,
            "roll_min_close": roll_min_close,
            "sma_min_n": sma_min_n,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_sigma, vol_n, min_n, hold_max):
    ind = indicators(df, k_sigma, vol_n, min_n, hold_max)
    close = df["close"]
    volume = df["volume"]

    # (1) Caída fuerte de la barra actual respecto a su volatilidad reciente.
    cond_drop = ind["returns"] < (-k_sigma * ind["roll_std"])
    # (2) Sin confirmación de flujo: volumen de tics por debajo de la mediana.
    cond_novolume = volume < ind["roll_vol_median"]
    # (3) Nuevo mínimo local: cierre por debajo del mínimo de min_n barras previas.
    cond_newlow = close < ind["roll_min_close"]

    raw_entry = (cond_drop & cond_novolume & cond_newlow).fillna(False)

    # Salida por recuperación: el cierre supera la SMA de min_n barras.
    exit_recover = (close > ind["sma_min_n"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.values
    exit_recover_vals = exit_recover.values

    in_position = False
    entry_bar = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            if exit_recover_vals[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_bar = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s