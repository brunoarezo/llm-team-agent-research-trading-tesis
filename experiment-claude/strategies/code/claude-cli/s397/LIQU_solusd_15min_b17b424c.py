import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_act": (20, 250, "int"),
    "umbral_act": (0.3, 0.9, "float"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, ventana_act, umbral_act, hold_bars):
    volume = df["volume"]
    close = df["close"]

    vol_media = volume.rolling(ventana_act, min_periods=ventana_act).mean()
    act = volume / vol_media

    precio_media = close.rolling(ventana_act, min_periods=ventana_act).mean()
    debajo_media = close < precio_media

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["vol_media"] = vol_media
    out["precio_media"] = precio_media
    out["debajo_media"] = debajo_media.astype(float)
    return out


def generate_signals(df, ventana_act, umbral_act, hold_bars):
    ind = indicators(df, ventana_act, umbral_act, hold_bars)
    act = ind["act"]
    debajo_media = ind["debajo_media"].astype(bool)

    entries_raw = (act < umbral_act) & debajo_media

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_pos = False
    bars_in_pos = 0

    act_vals = act.values
    entries_raw_vals = entries_raw.values
    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_pos:
            if entries_raw_vals[i]:
                entries_vals[i] = True
                in_pos = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            actividad_volvio = act_vals[i] > 1.0 if not np.isnan(act_vals[i]) else False
            if bars_in_pos >= hold_bars or actividad_volvio:
                exits_vals[i] = True
                in_pos = False
                bars_in_pos = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits