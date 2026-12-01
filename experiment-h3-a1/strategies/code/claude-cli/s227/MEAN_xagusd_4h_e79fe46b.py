import pandas as pd
import numpy as np

PARAM_SPACE = {
    "desp_umbral": (0.2, 2.5, "float"),
    "vol_n": (8, 40, "int"),
    "tic_mult": (0.4, 2.2, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, desp_umbral, vol_n, tic_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    vol_n_i = int(vol_n)

    # Retorno acumulado de 2 barras (desplazamiento)
    ret2 = close / close.shift(2) - 1.0

    # Desviación de ret2 estimada SOLO con información pasada (excluye la barra actual)
    std2 = ret2.shift(1).rolling(vol_n_i, min_periods=vol_n_i).std()

    # Actividad de tics aproximada por volumen de las 2 últimas barras
    vol_sum2 = volume + volume.shift(1)

    # Volumen medio de referencia, también solo con información pasada
    vol_avg_prev = volume.shift(1).rolling(vol_n_i, min_periods=vol_n_i).mean()

    desp_z = ret2 / std2.replace(0.0, np.nan)
    vol_ratio = vol_sum2 / vol_avg_prev.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret2": ret2,
            "std2": std2,
            "vol_sum2": vol_sum2,
            "vol_avg_prev": vol_avg_prev,
            "desp_z": desp_z,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, desp_umbral, vol_n, tic_mult, hold_max):
    ind = indicators(df, desp_umbral, vol_n, tic_mult, hold_max)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = (ind["ret2"] < -desp_umbral * ind["std2"]) & (
        ind["vol_sum2"] < tic_mult * ind["vol_avg_prev"]
    )
    entry_cond = entry_cond.fillna(False)

    close_vals = close.values
    entry_cond_vals = entry_cond.values

    hold_max_i = int(round(hold_max))
    if hold_max_i < 1:
        hold_max_i = 1

    in_position = False
    entry_level = np.nan
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if i >= 2 and entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_level = close_vals[i - 2]
                entry_idx = i
        else:
            bars_held = i - entry_idx
            if close_vals[i] > entry_level or bars_held >= hold_max_i:
                exits.iloc[i] = True
                in_position = False
                entry_level = np.nan
                entry_idx = -1

    return entries, exits