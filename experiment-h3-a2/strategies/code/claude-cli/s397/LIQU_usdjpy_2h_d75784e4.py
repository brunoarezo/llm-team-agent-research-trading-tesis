import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_act": (40, 250, "int"),
    "umbral_actividad": (0.3, 0.8, "float"),
    "rango_max": (0.6, 2.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, ventana_act, umbral_actividad, rango_max, hold_bars):
    df = df.copy()

    volume = df["volume"].astype(float)
    open_ = df["open"].astype(float)
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    vol_media = volume.rolling(window=ventana_act, min_periods=ventana_act).mean()
    ticks_rel = volume / vol_media

    bar_return = close / open_ - 1.0

    rango_barra = high - low
    rango_media = rango_barra.rolling(window=ventana_act, min_periods=ventana_act).mean()
    rango_rel = rango_barra / rango_media

    out = pd.DataFrame(index=df.index)
    out["ticks_rel"] = ticks_rel
    out["bar_return"] = bar_return
    out["rango_rel"] = rango_rel
    out["vol_media"] = vol_media
    out["rango_media"] = rango_media

    return out


def generate_signals(df, ventana_act, umbral_actividad, rango_max, hold_bars):
    ind = indicators(df, ventana_act, umbral_actividad, rango_max, hold_bars)

    ticks_rel = ind["ticks_rel"]
    bar_return = ind["bar_return"]
    rango_rel = ind["rango_rel"]

    n = len(df)

    condicion_entrada = (
        (ticks_rel < umbral_actividad)
        & (bar_return < 0.0)
        & (rango_rel <= rango_max)
    )
    condicion_entrada = condicion_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].astype(float).to_numpy()
    ticks_rel_arr = ticks_rel.to_numpy()
    entrada_arr = condicion_entrada.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entrada_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
        else:
            liquidez_volvio = (
                not np.isnan(ticks_rel_arr[i])
                and ticks_rel_arr[i] > 1.0
                and close[i] > entry_price
            )
            tiempo_cumplido = (i - entry_idx) >= hold_bars

            if liquidez_volvio or tiempo_cumplido:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits