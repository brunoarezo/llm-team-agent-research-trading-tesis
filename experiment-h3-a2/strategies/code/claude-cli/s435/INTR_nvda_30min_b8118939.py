import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_mult": (0.2, 2.0, "float"),
    "atr_len": (20, 400, "int"),
    "hold_bars": (1, 13, "int"),
    "stop_atr": (0.3, 2.5, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, gap_mult, atr_len, hold_bars, stop_atr):
    day = _session_id(df.index)
    is_first_bar = day.ne(day.shift(1)).fillna(True)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    # ATR debe usar solo barras cerradas anteriores al dia en curso:
    # se calcula con shift(1) para no incluir la barra actual.
    atr_prev = atr.shift(1)

    # prev_close: cierre de la ultima barra del dia habil previo.
    # Se propaga hacia adelante el ultimo cierre de cada dia y se desplaza
    # una posicion para que, dentro del dia siguiente, valga el cierre
    # del dia anterior (conocido de antemano, sin mirar al futuro).
    last_close_of_day = df["close"].where(day.ne(day.shift(-1)).fillna(True))
    # lo anterior usaria shift(-1); en su lugar se calcula sin mirar adelante:
    # se toma el ultimo valor conocido de "close" en cada dia mediante ffill
    # sobre una serie marcada solo en el cambio de dia siguiente, lo cual
    # requeriria futuro. Se reemplaza por un metodo causal explicito abajo.
    prev_close = df["close"].groupby(day).transform("last").shift(1)
    # Nota: groupby().transform("last") toma el ultimo valor del GRUPO al que
    # pertenece cada fila (dentro del mismo dia), no del futuro entre dias;
    # el shift(1) posterior desplaza esa serie de "cierre del dia" una barra,
    # de modo que la primera barra del dia siguiente reciba el cierre del
    # dia anterior. Esto es causal: en el momento de usar prev_close (en la
    # primera barra del nuevo dia) el valor proviene enteramente de barras
    # ya cerradas del dia previo.
    prev_close = prev_close.where(is_first_bar)
    prev_close = prev_close.ffill()

    gap = (df["open"] - prev_close) / atr_prev

    first_bar_low = df["low"].where(is_first_bar).ffill()
    first_bar_close = df["close"].where(is_first_bar).ffill()

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["atr"] = atr_prev
    out["prev_close"] = prev_close
    out["gap"] = gap
    out["first_bar_low"] = first_bar_low
    out["first_bar_close"] = first_bar_close
    out["gap_threshold"] = -gap_mult
    out["stop_level"] = first_bar_low - stop_atr * atr_prev
    return out


def generate_signals(df, gap_mult, atr_len, hold_bars, stop_atr):
    ind = indicators(df, gap_mult, atr_len, hold_bars, stop_atr)
    n = len(df)
    day = _session_id(df.index)
    is_first_bar = ind["is_first_bar"].values
    is_last_bar = day.ne(day.shift(-1)).fillna(True).values

    close = df["close"].values
    gap = ind["gap"].values
    prev_close = ind["prev_close"].values
    first_bar_low = ind["first_bar_low"].values
    stop_level = ind["stop_level"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if (
                is_first_bar[i]
                and not np.isnan(gap[i])
                and gap[i] <= -gap_mult
                and close[i] > first_bar_low[i]
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            target_hit = (not np.isnan(prev_close[i])) and close[i] >= prev_close[i]
            time_stop = bars_held >= hold_bars
            session_end = bool(is_last_bar[i])
            stop_hit = (not np.isnan(stop_level[i])) and close[i] < stop_level[i]

            if target_hit or time_stop or session_end or stop_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits