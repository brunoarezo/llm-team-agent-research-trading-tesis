import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (20, 80, "int"),
    "n_vol": (10, 40, "int"),
    "mult_tics": (0.8, 2.5, "float"),
    "n_salida": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_canal, n_vol, mult_tics, n_salida, hold_max):
    n_canal = int(n_canal)
    n_vol = int(n_vol)
    n_salida = int(n_salida)
    hold_max = int(hold_max)

    canal_max = df["close"].rolling(n_canal, min_periods=n_canal).max().shift(1)
    canal_min_salida = df["close"].rolling(n_salida, min_periods=n_salida).min().shift(1)

    vol_media = df["volume"].rolling(n_vol, min_periods=n_vol).mean().shift(1)
    vol_ratio = df["volume"] / vol_media

    ruptura = df["close"] - canal_max
    participacion = vol_ratio - mult_tics

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["ruptura"] = ruptura
    out["participacion"] = participacion

    return out


def generate_signals(df, n_canal, n_vol, mult_tics, n_salida, hold_max):
    n_canal = int(n_canal)
    n_vol = int(n_vol)
    n_salida = int(n_salida)
    hold_max = int(hold_max)

    ind = indicators(df, n_canal, n_vol, mult_tics, n_salida, hold_max)

    ruptura_precio = df["close"] > ind["canal_max"]
    ruptura_volumen = df["volume"] > (mult_tics * ind["vol_media"])

    entries = (ruptura_precio & ruptura_volumen).fillna(False)

    canal_exit = (df["close"] < ind["canal_min_salida"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    bars_since_entry = 0
    in_position = False

    entries_arr = entries.to_numpy()
    canal_exit_arr = canal_exit.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_since_entry += 1
            if canal_exit_arr[i] or bars_since_entry >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits