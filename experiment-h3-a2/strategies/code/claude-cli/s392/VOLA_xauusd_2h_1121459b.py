import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (30, 200, "int"),
    "pct_rango": (0.75, 0.97, "float"),
    "ventana_tendencia": (50, 250, "int"),
    "ventana_salida": (3, 30, "int"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, ventana_rango, pct_rango, ventana_tendencia, ventana_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low

    rango_percentil = rango.rolling(ventana_rango).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    rango_total = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango_total

    media_tendencia = close.rolling(ventana_tendencia).mean()
    media_salida = close.rolling(ventana_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_percentil"] = rango_percentil
    out["posicion_cierre"] = posicion_cierre
    out["media_tendencia"] = media_tendencia
    out["media_salida"] = media_salida
    return out


def generate_signals(df, ventana_rango, pct_rango, ventana_tendencia, ventana_salida, hold_max):
    ind = indicators(df, ventana_rango, pct_rango, ventana_tendencia, ventana_salida, hold_max)

    close = df["close"]

    rango_extremo = ind["rango_percentil"] >= pct_rango
    cierre_debil = ind["posicion_cierre"] <= (1.0 / 3.0)
    sobre_tendencia = close > ind["media_tendencia"]

    entries_raw = (rango_extremo & cierre_debil & sobre_tendencia).fillna(False)
    entries = entries_raw.astype(bool)

    salida_media = (close > ind["media_salida"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    salida_media_arr = salida_media.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if salida_media_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits