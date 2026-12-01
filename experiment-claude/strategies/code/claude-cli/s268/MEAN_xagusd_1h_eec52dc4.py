import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "mult_desp": (1.2, 3.5, "float"),
    "mult_tics": (0.4, 1.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_vol, mult_desp, mult_tics, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    desp = (close - open_).abs() / close
    desp_media = desp.rolling(n_vol, min_periods=n_vol).mean()
    desp_rel = desp / desp_media

    tics_media = volume.rolling(n_vol, min_periods=n_vol).mean()
    tics_rel = volume / tics_media

    bajista = close < open_

    out = pd.DataFrame(index=df.index)
    out["desp"] = desp
    out["desp_rel"] = desp_rel
    out["tics_rel"] = tics_rel
    out["bajista"] = bajista
    return out


def generate_signals(df, n_vol, mult_desp, mult_tics, hold_max):
    ind = indicators(df, n_vol, mult_desp, mult_tics, hold_max)

    desp_rel_prev = ind["desp_rel"].shift(1)
    tics_rel_prev = ind["tics_rel"].shift(1)
    bajista_prev = ind["bajista"].shift(1)
    open_prev = df["open"].shift(1)

    condicion = (
        (desp_rel_prev > mult_desp)
        & (tics_rel_prev < mult_tics)
        & (bajista_prev.fillna(False))
    )

    entries = condicion.fillna(False)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    open_senal = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if close_arr[i] > open_senal or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                open_senal = np.nan
        if (not en_posicion) and entries_arr[i]:
            # la barra de señal es la anterior (i-1); su open es open_prev[i]
            open_senal = open_prev.iloc[i]
            if not np.isnan(open_senal):
                en_posicion = True
                barras_en_pos = 0
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits