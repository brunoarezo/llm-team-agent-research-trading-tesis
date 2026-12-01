import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "exp_k": (1.3, 3.0, "float"),
    "caida_frac": (0.2, 0.5, "float"),
    "vol_ratio_max": (0.5, 1.2, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, rango_n, exp_k, caida_frac, vol_ratio_max, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_medio = rango.rolling(rango_n).mean()
    expansion_ratio = rango / rango_medio

    pos_cierre = (close - low) / rango.replace(0, np.nan)

    vol_ratio = volume / volume.shift(1).replace(0, np.nan)

    punto_medio = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["expansion_ratio"] = expansion_ratio
    out["pos_cierre"] = pos_cierre
    out["vol_ratio"] = vol_ratio
    out["punto_medio"] = punto_medio
    return out


def generate_signals(df, rango_n, exp_k, caida_frac, vol_ratio_max, hold_max):
    ind = indicators(df, rango_n, exp_k, caida_frac, vol_ratio_max, hold_max)
    close = df["close"]
    low = df["low"]

    # barra de expansión detectada en t-1 (ya cerrada), confirmada con
    # normalización de actividad en la barra t (también ya cerrada al
    # momento de evaluar la señal en t)
    expansion_prev = (
        (ind["expansion_ratio"].shift(1) > exp_k)
        & (ind["pos_cierre"].shift(1) < caida_frac)
    )
    normalizacion_actual = ind["vol_ratio"] < vol_ratio_max

    entries = (expansion_prev & normalizacion_actual).fillna(False)

    # niveles de referencia fijados en la barra de expansión (t-1)
    punto_medio_exp = ind["punto_medio"].shift(1)
    low_exp = low.shift(1)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    punto_medio_arr = punto_medio_exp.to_numpy()
    low_exp_arr = low_exp.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    pm_ref = np.nan
    low_ref = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            recupera = (not np.isnan(pm_ref)) and close_arr[i] >= pm_ref
            stop = (not np.isnan(low_ref)) and close_arr[i] < low_ref
            tiempo = bars_in_pos >= hold_max
            if recupera or stop or tiempo:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
                pm_ref = np.nan
                low_ref = np.nan

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0
            pm_ref = punto_medio_arr[i]
            low_ref = low_exp_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits