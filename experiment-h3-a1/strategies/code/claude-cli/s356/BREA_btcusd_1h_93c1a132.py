import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_don": (10, 80, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "vent_vol": (5, 50, "int"),
    "vent_tend": (20, 150, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df, vent_don, mult_vol, vent_vol, vent_tend, hold_max):
    close = df["close"]
    volume = df["volume"]

    don_high_prev = close.shift(1).rolling(vent_don).max()
    don_low_exit_prev = close.shift(1).rolling(max(int(vent_don // 2), 2)).min()
    vol_media_prev = volume.shift(1).rolling(vent_vol).mean()
    tendencia = close.rolling(vent_tend).mean()

    out = pd.DataFrame(index=df.index)
    out["don_high_prev"] = don_high_prev
    out["don_low_exit_prev"] = don_low_exit_prev
    out["vol_media_prev"] = vol_media_prev
    out["vol_ratio"] = volume / vol_media_prev
    out["tendencia"] = tendencia
    out["ruptura"] = close > don_high_prev
    out["expansion_vol"] = volume > (mult_vol * vol_media_prev)
    out["sobre_tendencia"] = close > tendencia

    return out


def generate_signals(df, vent_don, mult_vol, vent_vol, vent_tend, hold_max):
    close = df["close"]
    ind = indicators(df, vent_don, mult_vol, vent_vol, vent_tend, hold_max)

    entries = (
        ind["ruptura"]
        & ind["expansion_vol"]
        & ind["sobre_tendencia"]
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    don_low_exit_prev = ind["don_low_exit_prev"].values
    close_vals = close.values
    entries_vals = entries.values

    in_pos = False
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            trail_stop = don_low_exit_prev[i]
            salida_trailing = (not np.isnan(trail_stop)) and (close_vals[i] < trail_stop)
            salida_tiempo = bars_in_pos >= hold_max
            if salida_trailing or salida_tiempo:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
        else:
            if entries_vals[i]:
                in_pos = True
                bars_in_pos = 0

    return entries, exits