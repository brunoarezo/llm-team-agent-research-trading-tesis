import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 240, "int"),
    "z_entry": (1.5, 4.0, "float"),
    "z_exit": (-0.5, 0.5, "float"),
    "hold_bars": (10, 60, "int"),
    "slope_lb": (10, 60, "int"),
}


def indicators(df, lookback, z_entry, z_exit, hold_bars, slope_lb):
    close = df["close"]

    # Media y desviación de varios días, calculadas solo con información
    # hasta t-1 (shift(1) antes de la ventana rodante).
    m = close.shift(1).rolling(window=lookback, min_periods=lookback).mean()
    d = close.shift(1).rolling(window=lookback, min_periods=lookback).std()

    # Desviación (en desv. típicas) del cierre actual respecto al nivel
    # de varios días.
    z = (close - m) / d

    # Pendiente de la media móvil sobre las últimas slope_lb barras.
    slope = (m - m.shift(slope_lb)) / slope_lb
    abs_slope = slope.abs()

    # Mediana histórica de |pendiente|, usando solo pendientes pasadas
    # (hasta t-1) para no mirar el futuro ni referenciarse a sí misma.
    median_abs_slope = abs_slope.shift(1).expanding(min_periods=slope_lb).median()

    no_trend_filter = abs_slope < median_abs_slope

    out = pd.DataFrame(
        {
            "m": m,
            "d": d,
            "z": z,
            "slope": slope,
            "abs_slope": abs_slope,
            "median_abs_slope": median_abs_slope,
            "no_trend_filter": no_trend_filter,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, z_entry, z_exit, hold_bars, slope_lb):
    ind = indicators(df, lookback, z_entry, z_exit, hold_bars, slope_lb)
    z = ind["z"]
    no_trend = ind["no_trend_filter"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    z_vals = z.to_numpy()
    nt_vals = no_trend.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        nti = nt_vals[i]

        if in_position:
            bars_held += 1
            zi_valid = not np.isnan(zi)
            if (zi_valid and zi >= -z_exit) or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if (
                not np.isnan(zi)
                and bool(nti) if nti is not None and not (isinstance(nti, float) and np.isnan(nti)) else False
            ) and zi <= -z_entry:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits