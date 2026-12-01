import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 8, "int"),
    "ancho_banda": (2, 10, "int"),
    "pct_actividad": (10, 50, "float"),
    "ventana_act": (48, 400, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, hora_ini, ancho_banda, pct_actividad, ventana_act, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret_prev = close.pct_change()

    vol_prev = volume.shift(1)

    pct_rank = (
        vol_prev.rolling(window=ventana_act, min_periods=ventana_act)
        .apply(lambda x: (x < x.iloc[-1]).sum() / len(x) * 100.0, raw=False)
    )

    is_saturday = df.index.dayofweek == 5
    hour = df.index.hour
    hora_fin = (hora_ini + ancho_banda) % 24
    if hora_fin > hora_ini:
        in_band = (hour >= hora_ini) & (hour < hora_fin)
    else:
        in_band = (hour >= hora_ini) | (hour < hora_fin)

    is_saturday = pd.Series(is_saturday, index=df.index)
    in_band = pd.Series(in_band, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_prev_bar"] = ret_prev.shift(1)
    out["vol_prev_bar"] = vol_prev
    out["pct_rank_vol"] = pct_rank
    out["is_saturday"] = is_saturday.astype(float)
    out["in_band"] = in_band.astype(float)
    return out


def generate_signals(df, hora_ini, ancho_banda, pct_actividad, ventana_act, hold_bars):
    ind = indicators(
        df,
        hora_ini=hora_ini,
        ancho_banda=ancho_banda,
        pct_actividad=pct_actividad,
        ventana_act=ventana_act,
        hold_bars=hold_bars,
    )

    low_activity = ind["pct_rank_vol"] <= pct_actividad
    negative_ret = ind["ret_prev_bar"] < 0
    in_window = (ind["is_saturday"] > 0) & (ind["in_band"] > 0)

    entries_raw = in_window & low_activity & negative_ret
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entry_idx = np.where(entries_raw.values)[0]
    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if i in entry_set:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits