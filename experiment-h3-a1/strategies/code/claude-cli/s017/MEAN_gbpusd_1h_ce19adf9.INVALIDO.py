import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (30, 250, "int"),
    "umbral": (0.5, 3.0, "float"),
    "absorcion": (0.3, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, lookback, umbral, absorcion, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno de barra (causal: usa close actual y el cierre previo)
    ret = close.pct_change()

    # Mínimo y desviación típica del retorno en una ventana móvil que
    # termina en la barra actual (ninguna barra futura entra en la ventana)
    roll_min_ret = ret.rolling(lookback, min_periods=lookback).min()
    roll_std_ret = ret.rolling(lookback, min_periods=lookback).std()

    # Umbral dinámico de caída extrema
    threshold = -umbral * roll_std_ret

    # Posición del cierre dentro del rango de su propia barra (0=low, 1=high)
    rng = (high - low).replace(0, np.nan)
    range_pos = (close - low) / rng

    out = pd.DataFrame(
        {
            "ret": ret,
            "roll_min_ret": roll_min_ret,
            "roll_std_ret": roll_std_ret,
            "threshold": threshold,
            "range_pos": range_pos,
        },
        index=df.index,
    )
    # hold_max no participa del valor continuo (solo rige la salida temporal),
    # se declara para mantener la firma alineada con PARAM_SPACE.
    _ = hold_max
    return out


def generate_signals(df, lookback, umbral, absorcion, hold_max):
    ind = indicators(df, lookback, umbral, absorcion, hold_max)

    ret = ind["ret"]
    roll_min_ret = ind["roll_min_ret"]
    threshold = ind["threshold"]
    range_pos = ind["range_pos"]

    # Condición de entrada (barra ya cerrada, sin datos futuros):
    #  - el retorno de la barra es el mínimo (la mayor caída) de las
    #    últimas `lookback` barras -> ret <= roll_min_ret equivale a
    #    "ret es el mínimo", ya que roll_min_ret incluye a ret en su ventana
    #  - esa caída supera `umbral` desviaciones típicas
    #  - el cierre queda en la parte alta de SU PROPIO rango (absorción)
    raw_entry = (ret <= roll_min_ret) & (ret < threshold) & (range_pos > absorcion)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = df["close"].to_numpy()
    high_v = df["high"].to_numpy()
    low_v = df["low"].to_numpy()
    raw_entry_v = raw_entry.to_numpy()

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if close_v[i] > entry_high:
                # Salida: el precio ya superó el alto de la barra de entrada
                exit_now = True
            elif close_v[i] < entry_low:
                # Salida: la absorción falló, el precio rompió el low de entrada
                exit_now = True
            elif bars_held >= hold_max:
                # Salida forzada por tiempo máximo en la operación
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                bars_held = 0
        else:
            if raw_entry_v[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high_v[i]
                entry_low = low_v[i]
                bars_held = 0

    return entries, exits