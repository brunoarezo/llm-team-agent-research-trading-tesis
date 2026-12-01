import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_ref": (24, 240, "int"),
    "tics_frac": (0.3, 0.8, "float"),
    "caida_pct": (0.2, 2.0, "float"),
    "hold_max": (2, 24, "int"),
    "stop_pct": (1.0, 5.0, "float"),
}


def indicators(df, vol_ref, tics_frac, caida_pct, hold_max, stop_pct):
    vol_ref = int(vol_ref)

    # Mediana del volumen de tics de las barras PREVIAS (sin incluir la actual).
    vol_median_prev = df["volume"].rolling(vol_ref).median().shift(1)

    # Ratio de volumen de la barra actual respecto a esa mediana histórica.
    tics_ratio = df["volume"] / vol_median_prev

    # Retorno de cierre a cierre de la barra actual, en porcentaje.
    ret_pct = df["close"].pct_change() * 100.0

    # Posición del cierre dentro del rango alto-bajo de la propia barra (0=low, 1=high).
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    range_pos = (df["close"] - df["low"]) / rng

    # Punto medio del rango de la barra (usado como objetivo de salida).
    mid_range = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(
        {
            "vol_median_prev": vol_median_prev,
            "tics_ratio": tics_ratio,
            "ret_pct": ret_pct,
            "range_pos": range_pos,
            "mid_range": mid_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_ref, tics_frac, caida_pct, hold_max, stop_pct):
    ind = indicators(df, vol_ref, tics_frac, caida_pct, hold_max, stop_pct)

    # Condiciones de entrada (todas sobre barras ya cerradas, sin datos futuros):
    # (1) libro adelgazado: volumen de la barra muy por debajo de la mediana histórica
    # (2) desplazamiento a la baja: retorno de la barra por debajo de -caida_pct
    # (3) cierre en el tercio inferior del rango de la propia barra
    raw_entry = (
        (ind["tics_ratio"] < tics_frac)
        & (ind["ret_pct"] < -caida_pct)
        & (ind["range_pos"] <= 1.0 / 3.0)
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    mid_range = ind["mid_range"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    hold_max_i = int(hold_max)

    in_position = False
    entry_price = np.nan
    target_mid = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                target_mid = mid_range[i]
                bars_held = 0
        else:
            bars_held += 1
            price = close[i]
            cond_recupera_mid = price >= target_mid
            cond_max_barras = bars_held >= hold_max_i
            cond_stop = price <= entry_price * (1.0 - stop_pct / 100.0)
            if cond_recupera_mid or cond_max_barras or cond_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits