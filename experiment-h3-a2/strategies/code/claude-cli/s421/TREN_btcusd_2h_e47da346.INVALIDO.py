import pandas as pd
import numpy as np

PARAM_SPACE = {
    "win": (20, 150, "int"),
    "frac_entry": (0.52, 0.80, "float"),
    "vol_long": (150, 600, "int"),
    "act_mult": (0.70, 1.30, "float"),
    "max_hold": (20, 200, "int"),
}


def indicators(df, win, frac_entry, vol_long, act_mult, max_hold):
    close = df["close"]
    volume = df["volume"]

    # Estadístico de signo: fracción de barras alcistas en la ventana móvil.
    up = (close > close.shift(1)).astype(float)
    frac = up.rolling(window=win, min_periods=win).mean()

    # Filtro de actividad: volumen reciente (ventana win) vs volumen de largo plazo.
    vol_short_ma = volume.rolling(window=win, min_periods=win).mean()
    vol_long_ma = volume.rolling(window=vol_long, min_periods=vol_long).mean()
    activity_ratio = vol_short_ma / vol_long_ma
    activity_ok = (activity_ratio > act_mult).astype(float)

    out = pd.DataFrame(index=df.index)
    out["up"] = up
    out["frac"] = frac
    out["vol_short_ma"] = vol_short_ma
    out["vol_long_ma"] = vol_long_ma
    out["activity_ratio"] = activity_ratio
    out["activity_ok"] = activity_ok
    return out


def generate_signals(df, win, frac_entry, vol_long, act_mult, max_hold):
    ind = indicators(df, win, frac_entry, vol_long, act_mult, max_hold)
    frac = ind["frac"]
    activity_ok = ind["activity_ok"].fillna(0).astype(bool)

    prev_frac = frac.shift(1)

    # Cruce ascendente de frac por encima del umbral de entrada, con filtro de actividad.
    entry_cond = (frac >= frac_entry) & (prev_frac < frac_entry) & activity_ok
    entry_cond = entry_cond.fillna(False)

    frac_below_half = (frac < 0.5).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = entry_cond.values
    exit_trigger_vals = frac_below_half.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_trigger_vals[i] or bars_in_position >= max_hold:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits