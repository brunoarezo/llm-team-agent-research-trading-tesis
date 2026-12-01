import numpy as np
import pandas as pd

# Hora fija (no parametrizada) del cierre de la sesión de contado
# estadounidense. Se asume que el índice está expresado en la referencia
# horaria habitual de los datos intradía de NYSE (barras horarias
# etiquetadas por su hora de inicio: 9,10,11,12,13,14,15 -> la barra que
# cierra a las 16:00 es la etiquetada "15").
HORA_CIERRE_SESION = 15

PARAM_SPACE = {
    "sesion_bars": (5, 30, "int"),
    "rango_n": (3, 20, "int"),
    "pct_debil": (0.15, 0.45, "float"),
    "hold_bars": (2, 12, "int"),
}


def _rango_pos(df, sesion_bars):
    high_roll = df["high"].rolling(sesion_bars, min_periods=sesion_bars).max()
    low_roll = df["low"].rolling(sesion_bars, min_periods=sesion_bars).min()
    rango = high_roll - low_roll
    rango_pos = (df["close"] - low_roll) / rango.replace(0.0, np.nan)
    return high_roll, low_roll, rango_pos


def _filtro_capitulacion(df, rango_n):
    """Series booleana (alineada con df.index, NaN salvo en la última
    barra de cada sesión) que indica si la sesión previa NO capituló:
    su cierre no fue el mínimo de las rango_n sesiones anteriores a ella."""
    last_bar_mask = df.index.hour == HORA_CIERRE_SESION
    session_close = df["close"].where(last_bar_mask).dropna()

    prev_close = session_close.shift(1)
    min_prev_n = session_close.shift(2).rolling(rango_n, min_periods=rango_n).min()

    no_capitulacion = prev_close > min_prev_n
    no_capitulacion_full = no_capitulacion.reindex(df.index)
    prev_close_full = prev_close.reindex(df.index)
    min_prev_n_full = min_prev_n.reindex(df.index)

    return last_bar_mask, no_capitulacion_full, prev_close_full, min_prev_n_full


def indicators(df, sesion_bars, rango_n, pct_debil, hold_bars):
    high_roll, low_roll, rango_pos = _rango_pos(df, sesion_bars)
    last_bar_mask, no_capitulacion_full, prev_close_full, min_prev_n_full = (
        _filtro_capitulacion(df, rango_n)
    )

    out = pd.DataFrame(index=df.index)
    out["high_roll"] = high_roll
    out["low_roll"] = low_roll
    out["rango_pos"] = rango_pos
    out["umbral_debil"] = pct_debil
    out["ultima_barra_sesion"] = last_bar_mask.astype(int)
    out["cierre_prev_sesion"] = prev_close_full
    out["min_n_sesiones_previas"] = min_prev_n_full
    out["no_capitulacion"] = no_capitulacion_full.astype(float)
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, sesion_bars, rango_n, pct_debil, hold_bars):
    ind = indicators(df, sesion_bars, rango_n, pct_debil, hold_bars)

    cierre_debil = ind["rango_pos"] <= pct_debil
    sin_capitulacion = ind["no_capitulacion"] == 1.0
    en_ultima_barra = ind["ultima_barra_sesion"] == 1

    entries = (en_ultima_barra & cierre_debil & sin_capitulacion).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits