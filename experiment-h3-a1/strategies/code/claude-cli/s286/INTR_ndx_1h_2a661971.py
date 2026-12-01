import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.003, 0.03, "float"),
    "hora_entrada": (13, 15, "int"),
    "hold_bars": (2, 6, "int"),
}


def _session_open(df):
    # Primera barra de cada jornada -> open de referencia para ret_sesion
    day = df.index.normalize()
    first_open = df.groupby(day)["open"].transform("first")
    return first_open


def indicators(df, umbral_ret, hora_entrada, hold_bars):
    day_open = _session_open(df)
    ret_sesion = df["close"] / day_open - 1.0

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["ret_sesion"] = ret_sesion
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["umbral_ret"] = umbral_ret
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, umbral_ret, hora_entrada, hold_bars):
    day = df.index.normalize()
    day_open = _session_open(df)
    ret_sesion = df["close"] / day_open - 1.0

    hora = df.index.hour
    es_hora_entrada = (hora == hora_entrada)

    sesion_bajista = ret_sesion <= -umbral_ret

    entries = pd.Series(es_hora_entrada & sesion_bajista, index=df.index).fillna(False)

    n = len(df)
    pos = np.arange(n)
    entry_pos = pos[entries.values]
    exit_pos = entry_pos + hold_bars
    exit_pos = exit_pos[exit_pos < n]

    exits = pd.Series(False, index=df.index)
    if len(exit_pos) > 0:
        exits.iloc[exit_pos] = True

    return entries, exits