import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_range": (15, 90, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "n_vol": (30, 220, "int"),
    "give_atr": (1.0, 4.0, "float"),
}


def indicators(df, n_range, vol_mult, n_vol, give_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    n_range = int(n_range)
    n_vol = int(n_vol)

    # Techo de rango: máximo de los cierres de las n_range barras previas (excluida la actual)
    range_ceiling = close.shift(1).rolling(window=n_range, min_periods=n_range).max()

    # Participación: volumen de la barra actual vs mediana del volumen de las n_vol barras previas
    vol_median = volume.shift(1).rolling(window=n_vol, min_periods=n_vol).median()
    vol_ratio = volume / vol_median

    # Posición del cierre dentro del rango high-low de la propia barra
    bar_range = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / bar_range

    # Punto medio de la barra (usado luego como ancla de salida)
    bar_midpoint = (high + low) / 2.0

    # ATR(14) clásico, usando solo información pasada
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["range_ceiling"] = range_ceiling
    out["vol_ratio"] = vol_ratio
    out["close_position"] = close_position
    out["bar_midpoint"] = bar_midpoint
    out["atr14"] = atr14
    return out


def generate_signals(df, n_range, vol_mult, n_vol, give_atr):
    close = df["close"]

    ind = indicators(df, n_range, vol_mult, n_vol, give_atr)

    breakout_cond = close > ind["range_ceiling"]
    participation_cond = ind["vol_ratio"] >= vol_mult
    strength_cond = ind["close_position"] >= (2.0 / 3.0)

    entries = breakout_cond & participation_cond & strength_cond
    entries = entries.fillna(False)

    # --- Construcción de la salida dependiente de la posición ---
    # Se recorre el índice una sola vez, manteniendo el estado de la posición
    # abierta: punto medio de la barra de ruptura y el máximo de cierres
    # alcanzado desde la entrada, para la invalidación por ATR.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    midpoint_anchor = np.nan
    max_close_since_entry = np.nan

    close_vals = close.values
    midpoint_vals = ind["bar_midpoint"].values
    atr_vals = ind["atr14"].values
    entries_vals = entries.values

    for i in range(n):
        c = close_vals[i]

        if in_position:
            if c > max_close_since_entry or np.isnan(max_close_since_entry):
                max_close_since_entry = c

            cond_midpoint = (not np.isnan(midpoint_anchor)) and (c < midpoint_anchor)
            cond_atr = (
                not np.isnan(atr_vals[i])
                and not np.isnan(max_close_since_entry)
                and c < (max_close_since_entry - give_atr * atr_vals[i])
            )

            if cond_midpoint or cond_atr:
                exits.iloc[i] = True
                in_position = False
                midpoint_anchor = np.nan
                max_close_since_entry = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            midpoint_anchor = midpoint_vals[i]
            max_close_since_entry = c

    return entries, exits