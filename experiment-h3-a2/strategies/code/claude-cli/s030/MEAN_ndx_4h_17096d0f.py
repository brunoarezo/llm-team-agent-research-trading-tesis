import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (3, 15, "int"),
    "n_vol": (10, 60, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_caida, n_vol, k_entrada, hold_max):
    close = df["close"]

    # Retorno de 1 barra (para estimar volatilidad reciente)
    ret1 = close.pct_change()

    # Retorno acumulado de las ultimas n_caida barras (usa solo datos ya cerrados)
    cum_ret = close / close.shift(n_caida) - 1.0

    # Volatilidad reciente de 1 barra, escalada a la ventana de n_caida barras
    vol_1bar = ret1.rolling(n_vol).std()
    vol_escala = vol_1bar * math.sqrt(n_caida)

    # Caida normalizada por la volatilidad tipica de ese horizonte
    norm_ret = cum_ret / vol_escala

    # Nivel de referencia para la salida: maximo de las n_caida barras
    # PREVIAS a la barra actual (shift(1) excluye la barra en curso)
    roll_max_prev = close.rolling(n_caida).max().shift(1)

    out = pd.DataFrame(
        {
            "ret1": ret1,
            "cum_ret": cum_ret,
            "vol_escala": vol_escala,
            "norm_ret": norm_ret,
            "roll_max_prev": roll_max_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, n_vol, k_entrada, hold_max):
    ind = indicators(df, n_caida, n_vol, k_entrada, hold_max)
    close = df["close"]
    norm_ret = ind["norm_ret"]
    roll_max_prev = ind["roll_max_prev"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    target_level = np.nan
    bars_held = 0

    norm_vals = norm_ret.to_numpy()
    close_vals = close.to_numpy()
    max_vals = roll_max_prev.to_numpy()

    for i in range(n):
        if not in_position:
            nr = norm_vals[i]
            lvl = max_vals[i]
            if not np.isnan(nr) and not np.isnan(lvl) and nr < -k_entrada:
                entries.iat[i] = True
                in_position = True
                target_level = lvl
                bars_held = 0
        else:
            bars_held += 1
            if close_vals[i] > target_level or bars_held >= hold_max:
                exits.iat[i] = True
                in_position = False
                target_level = np.nan

    return entries, exits