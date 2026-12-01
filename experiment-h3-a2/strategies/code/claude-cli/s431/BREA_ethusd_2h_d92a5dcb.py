import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_atr": (0.0, 1.5, "float"),
    "atr_len": (10, 250, "int"),
    "entry_window_bars": (3, 48, "int"),
    "hold_bars": (6, 150, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def _compute_atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def _weekend_breakout_state(df, atr):
    # Un solo pase hacia adelante: en cada barra solo se usa informacion
    # de esa barra y de barras anteriores. El rango de fin de semana y el
    # ATR "congelado" quedan fijos a partir de la primera barra del lunes
    # y no se vuelven a tocar hasta que el proximo fin de semana termine.
    n = len(df)
    dow = df.index.dayofweek.to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr_vals = atr.to_numpy()

    weekend_high_frozen = np.full(n, np.nan)
    weekend_low_frozen = np.full(n, np.nan)
    frozen_atr = np.full(n, np.nan)

    cur_w_high = np.nan
    cur_w_low = np.nan
    last_w_high = np.nan
    last_w_low = np.nan
    last_atr_snapshot = np.nan
    prev_is_weekend = False

    for i in range(n):
        is_weekend = dow[i] >= 5

        if is_weekend:
            if not prev_is_weekend:
                cur_w_high = high[i]
                cur_w_low = low[i]
            else:
                cur_w_high = max(cur_w_high, high[i])
                cur_w_low = min(cur_w_low, low[i])
            if not np.isnan(atr_vals[i]):
                last_atr_snapshot = atr_vals[i]
        else:
            if prev_is_weekend:
                last_w_high = cur_w_high
                last_w_low = cur_w_low

        weekend_high_frozen[i] = last_w_high
        weekend_low_frozen[i] = last_w_low
        frozen_atr[i] = last_atr_snapshot

        prev_is_weekend = is_weekend

    return weekend_high_frozen, weekend_low_frozen, frozen_atr


def indicators(df, buffer_atr, atr_len, entry_window_bars, hold_bars, stop_atr):
    atr = _compute_atr(df, atr_len)
    weekend_high, weekend_low, frozen_atr = _weekend_breakout_state(df, atr)

    weekend_high = pd.Series(weekend_high, index=df.index)
    weekend_low = pd.Series(weekend_low, index=df.index)
    frozen_atr = pd.Series(frozen_atr, index=df.index)
    breakout_level = weekend_high + buffer_atr * frozen_atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "weekend_high": weekend_high,
            "weekend_low": weekend_low,
            "frozen_atr": frozen_atr,
            "breakout_level": breakout_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, buffer_atr, atr_len, entry_window_bars, hold_bars, stop_atr):
    ind = indicators(df, buffer_atr, atr_len, entry_window_bars, hold_bars, stop_atr)

    close = df["close"].to_numpy()
    dow = df.index.dayofweek.to_numpy()
    breakout_level = ind["breakout_level"].to_numpy()
    weekend_high = ind["weekend_high"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    prev_dow = -1
    bars_since_monday = None
    window_used = False
    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        d = dow[i]
        is_monday_start = d == 0 and prev_dow != 0
        if is_monday_start:
            bars_since_monday = 0
            window_used = False
        elif bars_since_monday is not None:
            bars_since_monday += 1

        # Gestion de salida de una posicion abierta
        if in_position:
            bars_in_trade += 1
            stop_level = entry_price - stop_atr * atr_vals[i]
            hit_stop = (not np.isnan(stop_level)) and close[i] < stop_level
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

        # Entrada: solo si estamos planos, dentro de la ventana de entrada
        # del lunes, no se uso ya esa ventana esta semana, y hay un rango
        # de fin de semana valido para romper.
        if (
            not in_position
            and not window_used
            and bars_since_monday is not None
            and bars_since_monday < entry_window_bars
            and not np.isnan(breakout_level[i])
            and not np.isnan(weekend_high[i])
            and close[i] > breakout_level[i]
        ):
            entries[i] = True
            in_position = True
            entry_price = close[i]
            bars_in_trade = 0
            window_used = True

        prev_dow = d

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits