import numpy as np
import pandas as pd

# Prima de reversión tras impulso alcista/bajista extendido en USDCHF 4h
# Se compra cuando el retorno acumulado de las últimas `lookback` barras cae
# más de `k_entry` desviaciones típicas por debajo de cero (impulso bajista
# extendido y direccional, confirmado por una ruptura del mínimo previo al
# tramo) y se sale al recuperar `recovery_frac` de la caída frente al máximo
# previo al impulso, o tras `max_hold` barras, lo que ocurra antes.

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "k_entry": (1.0, 3.0, "float"),
    "recovery_frac": (0.2, 0.8, "float"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, lookback, vol_n, k_entry, recovery_frac, max_hold):
    close = df["close"]
    log_close = np.log(close)

    # Retorno logarítmico de una barra (cerrada) y su desviación típica
    # estimada sobre `vol_n` barras pasadas.
    ret1 = log_close.diff()
    vol1 = ret1.rolling(vol_n).std()

    # Retorno logarítmico acumulado sobre las últimas `lookback` barras
    # cerradas.
    cum_ret = log_close - log_close.shift(lookback)

    # Umbral de entrada: -k_entry desviaciones típicas de una barra,
    # escaladas a `lookback` barras (raíz del tiempo).
    entry_threshold = -k_entry * vol1 * np.sqrt(lookback)

    # Mínimo y máximo de las `lookback` barras previas al inicio del tramo
    # (es decir, el rango vigente justo antes de que arrancara el impulso).
    prior_min = close.shift(lookback).rolling(lookback).min()
    prior_max = close.shift(lookback).rolling(lookback).max()

    out = pd.DataFrame(
        {
            "cum_ret": cum_ret,
            "vol1": vol1,
            "entry_threshold": entry_threshold,
            "prior_min": prior_min,
            "prior_max": prior_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, vol_n, k_entry, recovery_frac, max_hold):
    ind = indicators(df, lookback, vol_n, k_entry, recovery_frac, max_hold)
    close = df["close"]

    # Condición de impulso bajista extendido, más fuerte que lo normal.
    cond_impulso = ind["cum_ret"] < ind["entry_threshold"]
    # Confirmación direccional: el cierre actual rompe por debajo del rango
    # vigente antes de que empezara el tramo (no es mera oscilación).
    cond_ruptura = close < ind["prior_min"]

    raw_entry = (cond_impulso & cond_ruptura).fillna(False).to_numpy()
    prior_max_vals = ind["prior_max"].to_numpy()
    close_vals = close.to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i] and not np.isnan(prior_max_vals[i]):
                entry_price = close_vals[i]
                pm = prior_max_vals[i]
                # Solo se abre si hay un recorrido real hasta el máximo
                # previo al impulso, para poder definir un nivel de salida.
                if pm > entry_price:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    recovery_level = entry_price + recovery_frac * (pm - entry_price)
        else:
            bars_held = i - entry_idx
            if close_vals[i] >= recovery_level or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False

    return entries, exits