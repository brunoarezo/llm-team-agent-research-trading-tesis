import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 22, "int"),
    "hold_bars": (1, 20, "int"),
    "stop_atr": (0.0, 5.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr, tr.rolling(atr_n, min_periods=atr_n).mean()


def _calendar_signals(df, entry_hour):
    # Todo lo usado aquí (día de la semana, hora, fecha calendario) proviene
    # únicamente del índice temporal (conocido de antemano para todo el
    # backtest, igual que en trading real se conoce el calendario), nunca de
    # precios. No se usa shift(-n), rolling centrado ni estadísticos de la
    # serie completa sobre OHLCV.
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    date_key = pd.Series(df.index.normalize(), index=df.index)

    # Primera barra del martes con hora >= entry_hour (si esa hora exacta no
    # existe como marca de barra, se toma la siguiente disponible ese día).
    eligible_entry = (dow == 1) & (hour >= entry_hour)
    entry_rank = eligible_entry.groupby(date_key).cumsum()
    entry_signal = eligible_entry & (entry_rank == 1)

    # Última barra (cronológicamente) de cada jueves: salida forzada antes
    # de exponerse al cierre del viernes.
    is_thursday = dow == 3
    rank_from_end = date_key.groupby(date_key).cumcount(ascending=False)
    last_bar_of_day = rank_from_end == 0
    forced_exit = is_thursday & last_bar_of_day

    return entry_signal, forced_exit


def indicators(df, entry_hour, hold_bars, stop_atr, atr_n):
    tr, atr = _atr(df, atr_n)
    entry_signal, forced_exit = _calendar_signals(df, entry_hour)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["stop_distance"] = stop_atr * atr
    out["day_of_week"] = df.index.dayofweek.astype(float)
    out["hour_of_day"] = df.index.hour.astype(float)
    out["entry_candidate"] = entry_signal.astype(float)
    out["forced_exit_calendar"] = forced_exit.astype(float)
    return out


def generate_signals(df, entry_hour, hold_bars, stop_atr, atr_n):
    _, atr = _atr(df, atr_n)
    entry_signal, forced_exit = _calendar_signals(df, entry_hour)

    entry_signal_vals = entry_signal.to_numpy()
    forced_exit_vals = forced_exit.to_numpy()
    atr_vals = atr.to_numpy()
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_since_entry = 0
    stop_level = -np.inf

    for i in range(n):
        exited_this_bar = False

        if in_pos:
            bars_since_entry += 1

            stop_hit = (stop_atr > 0.0) and (low_vals[i] <= stop_level)
            time_exit = bars_since_entry >= hold_bars
            calendar_exit = bool(forced_exit_vals[i])

            if stop_hit or time_exit or calendar_exit:
                exits_arr[i] = True
                in_pos = False
                bars_since_entry = 0
                stop_level = -np.inf
                exited_this_bar = True

        if (not in_pos) and (not exited_this_bar) and entry_signal_vals[i]:
            entries_arr[i] = True
            in_pos = True
            bars_since_entry = 0
            a = atr_vals[i]
            if stop_atr > 0.0 and not np.isnan(a) and a > 0:
                stop_level = close_vals[i] - stop_atr * a
            else:
                stop_level = -np.inf  # sin stop efectivo (deshabilitado o ATR aún no disponible)

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits