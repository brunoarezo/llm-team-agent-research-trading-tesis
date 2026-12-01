import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_min": (0.1, 1.3, "float"),
    "stop_mult": (0.3, 2.5, "float"),
    "hold_max": (2, 30, "int"),
}

_ATR_WINDOW = 50  # constante: no se expone como parámetro libre (eje inerte)


def _session_context(df):
    """Devuelve (session_first_open, prev_session_close, atr50, is_entry_bar)
    usando solo información de barras ya cerradas."""
    day = pd.Series(df.index.normalize(), index=df.index)

    # Apertura de la primera barra de cada sesion (dia), propagada a toda la sesion.
    session_first_open = df.groupby(day)["open"].transform("first")

    # Cierre de la ultima barra de cada sesion, desplazado una sesion hacia
    # adelante para obtener el cierre de la sesion ANTERIOR en cada fila.
    day_last_close = df.groupby(day)["close"].last()
    prev_day_last_close = day_last_close.shift(1)
    prev_close_map = prev_day_last_close.to_dict()
    prev_session_close = day.map(prev_close_map)

    # ATR de ventana fija (constante), calculado con barras ya cerradas.
    prev_close_bar = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_bar).abs(),
            (df["low"] - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(_ATR_WINDOW).mean()

    is_entry_bar = pd.Series(df.index.hour == 20, index=df.index)

    return session_first_open, prev_session_close, atr50, is_entry_bar


def indicators(df, drop_min, stop_mult, hold_max):
    session_first_open, prev_session_close, atr50, is_entry_bar = _session_context(df)

    # Distancia (en ATR) entre el cierre actual y la apertura de la propia
    # sesion: valor continuo que sustenta la condicion (a).
    drop_in_atr = (session_first_open - df["close"]) / atr50

    # Hueco respecto del cierre de la sesion anterior, en valor continuo
    # (positivo = sin hueco bajista, negativo = hueco bajista): condicion (b).
    gap_vs_prev_close = session_first_open - prev_session_close

    out = pd.DataFrame(
        {
            "session_first_open": session_first_open,
            "prev_session_close": prev_session_close,
            "atr50": atr50,
            "drop_in_atr": drop_in_atr,
            "gap_vs_prev_close": gap_vs_prev_close,
            "is_entry_bar": is_entry_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_min, stop_mult, hold_max):
    ind = indicators(df, drop_min, stop_mult, hold_max)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    n = len(df)

    session_first_open = ind["session_first_open"].values
    atr50 = ind["atr50"].values
    drop_in_atr = ind["drop_in_atr"].values
    gap_ok = ind["gap_vs_prev_close"].values  # >= 0 significa sin hueco bajista
    is_entry_bar = ind["is_entry_bar"].values.astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_close = np.nan
    entry_range = np.nan
    entry_session_open = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if (
                is_entry_bar[i]
                and not np.isnan(atr50[i])
                and not np.isnan(session_first_open[i])
                and not np.isnan(gap_ok[i])
                and drop_in_atr[i] >= drop_min
                and gap_ok[i] >= 0.0
            ):
                entries[i] = True
                in_position = True
                entry_close = close[i]
                entry_range = high[i] - low[i]
                entry_session_open = session_first_open[i]
                bars_held = 0
        else:
            bars_held += 1
            hit_target = close[i] > entry_session_open
            hit_stop = close[i] < (entry_close - stop_mult * entry_range)
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_close = np.nan
                entry_range = np.nan
                entry_session_open = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits