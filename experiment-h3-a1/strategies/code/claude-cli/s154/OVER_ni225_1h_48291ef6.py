import pandas as pd
import numpy as np

# Ventana de contado de Tokio asumida en la zona horaria del índice de datos.
# hora_apertura = 09:00 (primera barra de la reapertura, cubre 09:00-10:00)
# hora_cierre   = 15:00 (la barra 14:00-15:00 es la última barra de contado)
OPEN_HOUR = 9
CLOSE_HOUR = 15

PARAM_SPACE = {
    "n_ma": (20, 100, "int"),
    "ret_min": (-0.01, 0.01, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (7, 21, "int"),
}


def indicators(df, n_ma, ret_min, hold_bars, stop_atr, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = pd.Series(df.index.hour, index=df.index)

    # Barra que cierra la sesión de contado japonesa (14:00-15:00).
    is_close_bar = hour == (CLOSE_HOUR - 1)
    # Se propaga hacia adelante el último cierre de contado conocido: solo usa
    # información pasada (ffill no mira hacia el futuro).
    last_cash_close = close.where(is_close_bar).ffill()

    prev_close = close.shift(1)
    ret_us = np.log(prev_close) - np.log(last_cash_close)

    ma = close.rolling(n_ma).mean()

    prev_close_atr = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_atr).abs(),
            (low - prev_close_atr).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_us"] = ret_us
    out["ma"] = ma
    out["atr"] = atr
    return out


def generate_signals(df, n_ma, ret_min, hold_bars, stop_atr, atr_period):
    ind = indicators(df, n_ma, ret_min, hold_bars, stop_atr, atr_period)

    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    is_open_bar = hour == OPEN_HOUR

    regime_ok = close > ind["ma"]
    flow_ok = ind["ret_us"] >= ret_min
    valid = ind["ma"].notna() & ind["ret_us"].notna() & ind["atr"].notna()

    entry_signal = (is_open_bar & flow_ok & regime_ok & valid).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    hour_vals = hour.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(entry_atr)) and (close_vals[i] < stop_level)
            time_exit = bars_held >= hold_bars
            session_end = hour_vals[i] >= (CLOSE_HOUR - 1)

            if hit_stop or time_exit or session_end:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entry_signal[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits