import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tick_quantile": (0.1, 0.5, "float"),
    "lookback_bars": (20, 150, "int"),
    "ret_bars": (1, 5, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, tick_quantile, lookback_bars, ret_bars, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Volumen rodante de 'lookback_bars' barras completas (excluye la barra actual)
    vol_shifted = volume.shift(1)
    rolling_quantile = vol_shifted.rolling(window=lookback_bars, min_periods=lookback_bars).quantile(tick_quantile)

    # Posición relativa de la barra actual de volumen respecto a su propio umbral histórico
    vol_vs_threshold = volume - rolling_quantile

    # Retroceso: variación del cierre respecto a 'ret_bars' barras atras
    close_ret = close - close.shift(ret_bars)

    # Posicion del cierre dentro de su propio rango high-low de la barra
    bar_range = high - low
    close_position_in_range = np.where(bar_range > 0, (close - low) / bar_range, np.nan)
    close_position_in_range = pd.Series(close_position_in_range, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rolling_quantile_volume"] = rolling_quantile
    out["vol_vs_threshold"] = vol_vs_threshold
    out["close_ret"] = close_ret
    out["close_position_in_range"] = close_position_in_range

    return out


def generate_signals(df, tick_quantile, lookback_bars, ret_bars, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, tick_quantile, lookback_bars, ret_bars, hold_bars)

    # Identificar la sesión de cada barra usando la fecha calendario del indice
    session_date = pd.Series(df.index.date, index=df.index)

    # Posicion ordinal de la barra dentro de su sesion (0-indexed)
    bar_pos_in_session = session_date.groupby(session_date).cumcount()
    # Tamaño de la sesion para saber si es la ultima barra
    session_size = session_date.map(session_date.value_counts())
    is_first_bar = bar_pos_in_session == 0
    is_last_bar = bar_pos_in_session == (session_size - 1)

    # Condicion 1: volumen de tics por debajo del quantile historico
    cond_low_volume = volume < ind["rolling_quantile_volume"]

    # Condicion 2: retroceso materializado (cierre por debajo del cierre de ret_bars atras)
    cond_pullback = ind["close_ret"] < 0

    # Condicion 3: cierre en el tercio inferior de su propio rango high-low
    cond_lower_third = ind["close_position_in_range"] <= (1.0 / 3.0)

    # Condicion 4: excluir primera y ultima barra de la sesion
    cond_mid_session = (~is_first_bar) & (~is_last_bar)

    valid_data = ind["rolling_quantile_volume"].notna() & ind["close_ret"].notna() & ind["close_position_in_range"].notna()

    signal_bar = cond_low_volume & cond_pullback & cond_lower_third & cond_mid_session & valid_data

    # Entrada en la apertura de la barra siguiente -> se traduce a entrar en la barra siguiente
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    # Para las salidas necesitamos recordar el maximo de la barra de señal y cuantas barras han pasado
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar_idx = -1
    signal_high = np.nan

    close_vals = close.values
    high_vals = high.values
    entries_vals = entries.values
    is_last_bar_vals = is_last_bar.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar_idx
            cond_a = close_vals[i] > signal_high
            cond_b = bars_held >= hold_bars
            cond_c = is_last_bar_vals[i]
            if cond_a or cond_b or cond_c:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entries_vals[i]:
            # La barra de señal es la anterior (i-1), de ahi tomamos su maximo
            signal_high = high_vals[i - 1] if i - 1 >= 0 else np.nan
            if not np.isnan(signal_high):
                in_position = True
                entry_bar_idx = i
            else:
                entries.iloc[i] = False

    return entries, exits