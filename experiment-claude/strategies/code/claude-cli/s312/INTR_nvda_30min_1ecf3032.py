import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr": (0.3, 2.5, "float"),   # tamaño mínimo del hueco bajista, en múltiplos de ATR
    "atr_n": (5, 30, "int"),          # periodo del ATR (barras de 30min)
    "sma_n": (20, 100, "int"),        # periodo de la SMA de régimen (barras de 30min)
    "hold_max": (2, 12, "int"),       # máximo de barras de 30min en la operación
}


def indicators(df, gap_atr, atr_n, sma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- Detección de primera barra de sesión (sin mirar al futuro) ---
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)
    is_first_bar = (dates != prev_dates)

    # --- Última barra de la sesión regular (16:00 ET = barra que abre 15:30) ---
    bar_times = pd.Series(df.index.time, index=df.index)
    session_end_time = pd.Timestamp("15:30").time()
    is_last_bar = bar_times == session_end_time

    # --- Cierre de la barra anterior (para ATR y para el cierre de la sesión previa) ---
    prev_close_bar = close.shift(1)

    # True Range clásico, usando solo datos hasta la barra actual
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_bar).abs(),
            (low - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con barras PREVIAS (shift(1)) para no usar el rango de la
    # propia barra de gap al medir si el gap es "grande" respecto a lo normal
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    # SMA de régimen sobre el cierre
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    # Cierre de la sesión anterior: como is_first_bar marca el cambio de día,
    # el valor relevante es el cierre de la barra inmediatamente anterior
    # (última barra de la sesión previa), es decir prev_close_bar en las
    # barras donde is_first_bar es True.
    prev_session_close = prev_close_bar

    # Tamaño del hueco de apertura en unidades de ATR (positivo = hueco bajista)
    gap_size_atr = (prev_session_close - df["open"]) / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "prev_session_close": prev_session_close,
            "gap_size_atr": gap_size_atr,
            "is_first_bar": is_first_bar.astype(float),
            "is_last_bar": is_last_bar.astype(float),
            "above_sma": (close - sma),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_atr, atr_n, sma_n, hold_max):
    ind = indicators(df, gap_atr, atr_n, sma_n, hold_max)

    close = df["close"]
    low = df["low"]

    is_first_bar = ind["is_first_bar"] > 0.5
    is_last_bar = ind["is_last_bar"] > 0.5
    prev_session_close = ind["prev_session_close"]
    gap_size_atr = ind["gap_size_atr"]
    above_sma = close > ind["sma"]

    # Condiciones de entrada (todas evaluadas con datos de la barra actual
    # o anteriores, sin mirar al futuro)
    raw_entry = (
        is_first_bar
        & (gap_size_atr > gap_atr)
        & (close < prev_session_close)
        & above_sma
        & ind["sma"].notna()
        & ind["atr"].notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    prev_close_vals = prev_session_close.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    is_last_bar_vals = is_last_bar.to_numpy()

    in_position = False
    entry_low = np.nan
    entry_prev_close = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_low = low_vals[i]
                entry_prev_close = prev_close_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            c = close_vals[i]
            exit_now = False

            # (a) el hueco se cerró: prima cobrada
            if c >= entry_prev_close:
                exit_now = True
            # (b) el desequilibrio no era transitorio
            elif c < entry_low:
                exit_now = True
            # (c) tiempo máximo agotado
            elif bars_held >= hold_max:
                exit_now = True
            # cierre forzoso antes de fin de sesión
            elif is_last_bar_vals[i]:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                entry_prev_close = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits