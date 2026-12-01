import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (6, 9, "int"),
    "ratio_rango": (0.5, 2.0, "float"),
    "ventana_rango": (5, 60, "int"),
    "hold_bars": (2, 10, "int"),
}


def _asian_session_stats(df, hora_entrada):
    """
    Para cada barra calcula el retorno acumulado (A) y el rango acumulado
    del tramo asiático ya cerrado: desde el cierre de la barra de 21 UTC
    del día anterior hasta el cierre de la barra de (hora_entrada - 1),
    usando solo información ya cerrada al momento de la barra actual.
    """
    idx = df.index
    hours = idx.hour

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Marca de inicio de tramo asiático: la barra de las 21 UTC (cierre que
    # sirve de ancla). Usamos un id de "sesión asiática" que agrupa desde
    # justo después de las 21 UTC hasta la hora_entrada - 1 del día siguiente.
    # Construimos un contador de sesión que se incrementa cada vez que se
    # cruza la hora 21 (cierre ancla).
    session_id = (hours == 21).cumsum()

    # Precio de referencia (cierre de la barra de 21 UTC) propagado hacia
    # adelante dentro de cada sesión -> no usa información futura.
    anchor_close = close.where(hours == 21).ffill()

    # Máximo y mínimo acumulados DENTRO de la sesión en curso, usando solo
    # barras ya cerradas (shift(1) excluye la barra actual del acumulado,
    # de modo que el valor representa el tramo asiático "ya cerrado" hasta
    # la barra anterior).
    grp = session_id
    high_shift = high.shift(1)
    low_shift = low.shift(1)
    close_shift = close.shift(1)

    cum_high = high_shift.groupby(grp).cummax()
    cum_low = low_shift.groupby(grp).cummin()

    # Retorno acumulado del tramo asiático cerrado: desde anchor_close
    # hasta el cierre de la barra anterior a la actual.
    asian_ret = (close_shift - anchor_close) / anchor_close

    # Rango acumulado del tramo asiático cerrado.
    asian_range = (cum_high - cum_low) / anchor_close

    return asian_ret, asian_range, session_id


def _entry_hour_asian_range_avg(df, asian_range, session_id, hora_entrada, ventana_rango):
    """
    Media del rango asiático de los 'ventana_rango' días hábiles anteriores,
    evaluada solo en las barras de hora_entrada (una observación por día),
    usando exclusivamente sesiones ya completadas antes del día actual.
    """
    hours = df.index.hour
    is_entry_hour = hours == hora_entrada

    # Valor del rango asiático en la barra de entrada de cada día (ya es
    # información cerrada: usa cum_high/cum_low desde la barra anterior).
    range_at_entry = asian_range.where(is_entry_hour)

    # Serie compacta solo con los valores en horas de entrada, preservando
    # el índice original mediante reindex tras el cálculo rolling.
    range_series = range_at_entry.dropna()

    # Media móvil de los 'ventana_rango' valores previos (excluyendo el
    # valor del día actual mediante shift(1) antes del rolling).
    avg_prev = range_series.shift(1).rolling(window=ventana_rango, min_periods=ventana_rango).mean()

    # Reexpandir a la frecuencia original alineado con df.index.
    avg_full = avg_prev.reindex(df.index)
    avg_full = avg_full.ffill()

    return avg_full


def indicators(df, hora_entrada, ratio_rango, ventana_rango, hold_bars):
    asian_ret, asian_range, session_id = _asian_session_stats(df, hora_entrada)
    avg_range_prev = _entry_hour_asian_range_avg(
        df, asian_range, session_id, hora_entrada, ventana_rango
    )

    out = pd.DataFrame(index=df.index)
    out["asian_return"] = asian_ret
    out["asian_range"] = asian_range
    out["avg_asian_range_prev"] = avg_range_prev
    out["range_ratio"] = asian_range / avg_range_prev
    out["threshold"] = ratio_rango
    return out


def generate_signals(df, hora_entrada, ratio_rango, ventana_rango, hold_bars):
    hours = df.index.hour

    asian_ret, asian_range, session_id = _asian_session_stats(df, hora_entrada)
    avg_range_prev = _entry_hour_asian_range_avg(
        df, asian_range, session_id, hora_entrada, ventana_rango
    )

    is_entry_hour = hours == hora_entrada
    cond_negative = asian_ret < 0
    cond_thin_book = asian_range < (ratio_rango * avg_range_prev)

    entries = (is_entry_hour & cond_negative & cond_thin_book).fillna(False)
    entries = entries.astype(bool).copy()

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_arr[exit_positions[valid]] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits