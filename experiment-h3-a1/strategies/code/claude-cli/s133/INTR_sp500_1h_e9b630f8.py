import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (3, 12, "int"),
    "hold_bars": (1, 8, "int"),
    "ret_n": (1, 10, "int"),
}


def indicators(df, hora_entrada, hold_bars, ret_n):
    hour = df.index.hour.to_series(index=df.index).astype(float)

    # Retorno de las últimas ret_n barras ya cerradas (sin usar datos futuros).
    ret_reciente = df["close"].pct_change(ret_n)

    # Marca continua (0/1) de si la barra cae en la hora objetivo de entrada.
    en_ventana_hora = (hour == float(hora_entrada)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["ret_n_bars"] = ret_reciente
    out["en_ventana_hora"] = en_ventana_hora
    return out


def generate_signals(df, hora_entrada, hold_bars, ret_n):
    ind = indicators(df, hora_entrada, hold_bars, ret_n)

    en_hora = ind["en_ventana_hora"] > 0.5
    ret_ok = ind["ret_n_bars"] >= 0.0

    entries = (en_hora & ret_ok).fillna(False).astype(bool)

    # Salida puramente temporal: hold_bars barras después de cada entrada.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits