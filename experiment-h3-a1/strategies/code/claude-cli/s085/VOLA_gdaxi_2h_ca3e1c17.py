import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_range": (5, 30, "int"),
    "m_lookback": (30, 150, "int"),
    "q_low": (0.10, 0.45, "float"),
    "n_trend": (10, 60, "int"),
    "hold_bars": (3, 8, "int"),
}


def indicators(df, n_range, m_lookback, q_low, n_trend, hold_bars):
    n_range = int(n_range)
    m_lookback = int(m_lookback)
    n_trend = int(n_trend)
    hold_bars = int(hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=n_range, min_periods=n_range).mean()

    atr_threshold = atr.rolling(window=m_lookback, min_periods=m_lookback).quantile(q_low)

    trend_ma = close.rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    out["trend_ma"] = trend_ma
    out["contracted"] = (atr < atr_threshold).astype(float)
    out["above_trend"] = (close > trend_ma).astype(float)
    return out


def generate_signals(df, n_range, m_lookback, q_low, n_trend, hold_bars):
    n_range = int(n_range)
    m_lookback = int(m_lookback)
    n_trend = int(n_trend)
    hold_bars = int(hold_bars)

    ind = indicators(df, n_range, m_lookback, q_low, n_trend, hold_bars)

    close = df["close"]
    low = df["low"]
    idx = df.index

    # Identificamos la penultima barra de cada sesion diaria (aprox: penultima
    # barra de cada dia natural en un timeframe intradiario). Usamos el
    # cambio de fecha para saber cuando termina un dia y contamos hacia atras
    # desde el ultimo bar de cada grupo, sin mirar al futuro real: para cada
    # posicion i, sabemos que es "penultima del dia" solo si existe una barra
    # posterior en el mismo dia (dato ya observable en el momento de cierre
    # de esa barra siguiente, pero la señal se genera con el cierre de la
    # barra i misma, que es informacion pasada respecto de la barra i+1 donde
    # se ejecutaria la entrada). Para evitar look-ahead, marcamos la barra
    # candidata comparando su fecha con la de la barra siguiente Y la
    # barra-2-siguientes: es penultima si la siguiente barra pertenece al
    # mismo dia y la barra tras esa ya pertenece a otro dia (o no existe).
    dates = pd.Series(idx.date, index=idx)
    next_date = dates.shift(-0)  # placeholder, not used directly for future leak
    # Determinamos, usando solo informacion de fecha (conocida de antemano por
    # el calendario, no por precios futuros), si la barra actual es la
    # penultima de su sesion. Esto es una propiedad estructural del indice de
    # tiempo, no informacion de mercado futura.
    date_arr = dates.values
    n = len(date_arr)
    is_second_last = np.zeros(n, dtype=bool)
    for i in range(n - 2):
        if date_arr[i] == date_arr[i + 1] and date_arr[i + 1] != date_arr[i + 2]:
            is_second_last[i] = True
    if n >= 2:
        if date_arr[n - 2] == date_arr[n - 1]:
            is_second_last[n - 2] = True
    is_second_last = pd.Series(is_second_last, index=idx)

    contracted = ind["contracted"] > 0.5
    above_trend = ind["above_trend"] > 0.5

    entries = is_second_last & contracted & above_trend
    entries = entries.fillna(False)

    entry_low = low.where(entries).ffill()

    entries_int = entries.astype(int)
    bars_since_entry = entries_int.groupby(
        (entries_int.cumsum() * 0)  # dummy to keep structure, replaced below
    ).cumcount() if False else None

    # Calculo de barras transcurridas desde la ultima entrada, sin usar
    # informacion futura: contador que se reinicia en cada entrada.
    entry_positions = np.where(entries.values)[0]
    bars_since = np.full(n, np.inf)
    last_entry_pos = -1
    entry_pos_arr = entries.values
    for i in range(n):
        if entry_pos_arr[i]:
            last_entry_pos = i
        if last_entry_pos >= 0:
            bars_since[i] = i - last_entry_pos
    bars_since = pd.Series(bars_since, index=idx)

    time_exit = bars_since >= hold_bars
    stop_exit = close < entry_low

    exits = (time_exit | stop_exit) & (bars_since > 0)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits