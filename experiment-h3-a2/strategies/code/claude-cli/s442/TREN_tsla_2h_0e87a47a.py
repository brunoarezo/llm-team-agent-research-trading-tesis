import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_len": (4, 30, "int"),
    "vol_len": (20, 100, "int"),
    "entry_z": (0.3, 2.0, "float"),
    "exit_z": (-0.75, 0.5, "float"),
}


def indicators(df, mom_len, vol_len, entry_z, exit_z):
    close = df["close"]

    # día de sesión: cambia cuando la fecha calendario cambia
    day = pd.Series(df.index, index=df.index).dt.date
    same_day = day == day.shift(1)

    # retorno log barra a barra, puesto a 0 cuando cruza el hueco nocturno
    # o en la primera barra de la serie
    raw_ret = np.log(close / close.shift(1))
    r = raw_ret.where(same_day, 0.0)
    r = r.fillna(0.0)

    # marca si la barra es la primera del día (para no operar sobre el hueco)
    is_first_of_day = ~same_day

    # camino acumulado dentro de sesión (sin el salto nocturno)
    P = r.cumsum()

    # momentum del camino: diferencia sobre mom_len barras
    M = P - P.shift(mom_len)

    # normalización por la volatilidad del retorno intrabarra-de-sesión
    vol = r.rolling(vol_len, min_periods=vol_len).std(ddof=0)
    denom = vol * math.sqrt(mom_len)
    denom = denom.replace(0.0, np.nan)

    M_norm = M / denom

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["P"] = P
    out["M"] = M
    out["vol"] = vol
    out["M_norm"] = M_norm
    out["is_first_of_day"] = is_first_of_day
    return out


def generate_signals(df, mom_len, vol_len, entry_z, exit_z):
    ind = indicators(df, mom_len, vol_len, entry_z, exit_z)
    M_norm = ind["M_norm"]
    is_first_of_day = ind["is_first_of_day"]

    valid = M_norm.notna()

    entries = (M_norm > entry_z) & (~is_first_of_day) & valid
    exits = (M_norm < exit_z) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits