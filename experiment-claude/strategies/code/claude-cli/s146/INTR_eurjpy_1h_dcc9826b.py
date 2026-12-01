import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 9, "int"),
    "sesion_n": (4, 12, "int"),
    "umbral_ret": (0.2, 2.5, "float"),
    "vol_n": (20, 120, "int"),
    "hold_bars": (2, 12, "int"),
}


def _session_return(df, sesion_n):
    """Retorno acumulado de las sesion_n barras ya cerradas anteriores
    a la barra actual (no incluye la barra actual)."""
    close = df["close"]
    # close.shift(1) = último cierre ya cerrado antes de la barra actual
    # close.shift(1 + sesion_n) = cierre sesion_n barras antes de ese
    ret = close.shift(1) / close.shift(1 + sesion_n) - 1.0
    return ret


def indicators(df, hora_entrada, sesion_n, umbral_ret, vol_n, hold_bars):
    close = df["close"]

    sess_ret = _session_return(df, sesion_n)

    # volatilidad (desviación típica) de los retornos de igual horizonte,
    # calculada solo con datos ya conocidos hasta la barra anterior.
    # Usamos la serie de retornos de horizonte sesion_n, ya desplazada
    # (sess_ret ya solo usa información hasta shift(1)), y sobre ella
    # tomamos una rolling std de vol_n observaciones históricas.
    vol = sess_ret.rolling(window=vol_n, min_periods=vol_n).std()

    z_score = sess_ret / vol.replace(0, np.nan)

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sess_ret"] = sess_ret
    out["vol"] = vol
    out["z_score"] = z_score
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, sesion_n, umbral_ret, vol_n, hold_bars):
    ind = indicators(df, hora_entrada, sesion_n, umbral_ret, vol_n, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_entrada = (
        ind["es_hora_entrada"]
        & (ind["sess_ret"] > 0)
        & (ind["z_score"] > umbral_ret)
    )
    entries = cond_entrada.fillna(False)

    low = df["low"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    exit_arr = np.zeros(n, dtype=bool)
    in_position = False
    pos_entry_pos = -1
    stop_level = np.nan

    entry_set = set(entry_idx.tolist())

    i = 0
    while i < n:
        if not in_position:
            if i in entry_set:
                in_position = True
                pos_entry_pos = i
                stop_level = low.iloc[i]
        else:
            target_exit_pos = pos_entry_pos + hold_bars
            hit_stop = df["close"].iloc[i] < stop_level
            if i >= target_exit_pos or hit_stop:
                exit_arr[i] = True
                in_position = False
                pos_entry_pos = -1
                stop_level = np.nan
        i += 1

    # cierre forzoso si queda posición abierta al final de la serie
    if in_position:
        exit_arr[n - 1] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits