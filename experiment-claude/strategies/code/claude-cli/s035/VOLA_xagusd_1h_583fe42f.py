import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vent": (20, 150, "int"),
    "pct_rango": (0.55, 0.95, "float"),
    "pct_tics": (0.55, 0.95, "float"),
    "tercio_cierre": (0.20, 0.45, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, n_vent, pct_rango, pct_tics, tercio_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low)
    # proxy de "tics" (actividad): volumen de la barra, único proxy disponible en el marco
    tics = volume

    rango_rank = rango.rolling(n_vent, min_periods=n_vent).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )
    tics_rank = tics.rolling(n_vent, min_periods=n_vent).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    rango_seguro = rango.replace(0, np.nan)
    pos_cierre = (close - low) / rango_seguro

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["tics"] = tics
    out["rango_rank"] = rango_rank
    out["tics_rank"] = tics_rank
    out["pos_cierre"] = pos_cierre
    return out


def generate_signals(df, n_vent, pct_rango, pct_tics, tercio_cierre, hold_bars):
    ind = indicators(df, n_vent, pct_rango, pct_tics, tercio_cierre, hold_bars)

    condicion_rango = ind["rango_rank"] >= pct_rango
    condicion_tics = ind["tics_rank"] >= pct_tics
    condicion_capitulacion = ind["pos_cierre"] <= tercio_cierre

    entries = (condicion_rango & condicion_tics & condicion_capitulacion).fillna(False)

    high = df["high"]
    close = df["close"]
    n = len(df)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()

    for i in entry_idx:
        maximo_entrada = high_arr[i]
        limite = min(i + hold_bars, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if close_arr[j] > maximo_entrada:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite > i:
            exits.iloc[limite] = True

    return entries, exits