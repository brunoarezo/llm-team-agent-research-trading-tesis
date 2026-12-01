import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 8, "int"),
    "upper_frac": (0.5, 0.9, "float"),
    "stop_frac": (0.1, 1.5, "float"),
    "hold_max": (2, 24, "int"),
}


def _compute(df, or_bars, upper_frac, stop_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Un día calendario = una sesión (los datos de ndx en 30min ya
    # vienen acotados a la sesión americana).
    session_id = pd.Series(df.index.normalize(), index=df.index)
    bar_num = df.groupby(session_id).cumcount()

    # --- Rango de apertura construido de forma causal ---
    is_or = bar_num < or_bars
    running_or_high = high.where(is_or).groupby(session_id).cummax()
    running_or_low = low.where(is_or).groupby(session_id).cummin()
    # Se congela en cuanto cierra la barra or_bars-ésima y se propaga
    # hacia adelante solo con información ya conocida (ffill, nunca bfill).
    or_high = running_or_high.groupby(session_id).ffill()
    or_low = running_or_low.groupby(session_id).ffill()
    or_range = or_high - or_low

    # Posición del cierre dentro de su propia barra (tercio superior = cerca de 1).
    bar_range = high - low
    safe_range = bar_range.replace(0, np.nan)
    close_frac = ((close - low) / safe_range).fillna(1.0)

    # Nivel de stop: máximo del rango de apertura menos stop_frac * amplitud del rango.
    stop_level = or_high - stop_frac * or_range

    range_formed = bar_num >= or_bars

    return {
        "session_id": session_id,
        "bar_num": bar_num,
        "or_high": or_high,
        "or_low": or_low,
        "or_range": or_range,
        "close_frac": close_frac,
        "stop_level": stop_level,
        "range_formed": range_formed,
    }


def indicators(df, or_bars, upper_frac, stop_frac, hold_max):
    c = _compute(df, or_bars, upper_frac, stop_frac, hold_max)
    out = pd.DataFrame(index=df.index)
    out["or_high"] = c["or_high"]
    out["or_low"] = c["or_low"]
    out["or_range"] = c["or_range"]
    out["close_frac"] = c["close_frac"]
    out["stop_level"] = c["stop_level"]
    out["bar_num"] = c["bar_num"]
    return out


def generate_signals(df, or_bars, upper_frac, stop_frac, hold_max):
    c = _compute(df, or_bars, upper_frac, stop_frac, hold_max)
    close = df["close"]
    session_id = c["session_id"]
    bar_num = c["bar_num"]
    or_high = c["or_high"]
    close_frac = c["close_frac"]
    stop_level = c["stop_level"]
    range_formed = c["range_formed"]

    # Entrada: ruptura del rango de apertura con cierre en el tercio
    # superior de su propia barra, evaluada solo sobre barras cerradas.
    breakout = range_formed & or_high.notna() & (close > or_high) & (close_frac > upper_frac)

    # Una sola entrada por sesión: se conserva solo la primera ocurrencia.
    occurrence = breakout.groupby(session_id).cumsum()
    entries = (breakout & (occurrence == 1)).fillna(False).astype(bool)

    # Barra de entrada, propagada causalmente (ffill) dentro de la sesión
    # para poder medir barras transcurridas desde que se entró.
    entry_bar_num = pd.Series(np.where(entries, bar_num, np.nan), index=df.index)
    entry_bar_num = entry_bar_num.groupby(session_id).ffill()
    has_position = entry_bar_num.notna()
    bars_since_entry = bar_num - entry_bar_num

    stop_hit = close < stop_level
    hold_exceeded = bars_since_entry >= hold_max

    # Fin de sesión: dato estructural del índice/calendario (nº total de
    # barras de la sesión), no información futura del precio.
    session_last_bar = bar_num.groupby(session_id).transform("max")
    session_end = bar_num == session_last_bar

    exits = (has_position & (stop_hit | hold_exceeded | session_end)).fillna(False).astype(bool)

    return entries, exits