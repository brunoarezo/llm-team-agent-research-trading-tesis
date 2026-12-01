import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_sesiones": (5, 40, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
    "asian_close_hour": (3, 10, "int"),
}


def _session_stats(df, asian_close_hour):
    hour = df.index.hour
    day = pd.Series(df.index.normalize(), index=df.index)

    is_asian = hour < asian_close_hour
    is_london_open = hour == asian_close_hour

    asian_open_per_day = df.loc[is_asian, "open"].groupby(day[is_asian]).first()
    asian_close_per_day = df.loc[is_asian, "close"].groupby(day[is_asian]).last()
    asian_return_per_day = asian_close_per_day / asian_open_per_day - 1.0

    return day, is_london_open, asian_close_per_day, asian_return_per_day


def indicators(df, n_sesiones, k_sigma, hold_bars, asian_close_hour):
    day, is_london_open, asian_close_per_day, asian_return_per_day = _session_stats(
        df, asian_close_hour
    )

    # Desviación típica de las últimas n_sesiones sesiones asiáticas CERRADAS,
    # excluyendo la sesión actual (shift(1) antes del rolling -> sin fuga).
    std_per_day = asian_return_per_day.shift(1).rolling(n_sesiones, min_periods=n_sesiones).std()
    zscore_per_day = asian_return_per_day / std_per_day
    threshold_per_day = -k_sigma * std_per_day

    # Nivel de referencia: cierre de la sesión asiática ANTERIOR a la dislocada.
    exit_level_per_day = asian_close_per_day.shift(1)

    asian_session_return = pd.Series(np.nan, index=df.index)
    asian_return_std = pd.Series(np.nan, index=df.index)
    zscore = pd.Series(np.nan, index=df.index)
    threshold = pd.Series(np.nan, index=df.index)

    # Estos valores solo existen (y solo se conocen) en la primera barra
    # europea del día, justo cuando la sesión asiática ya cerró por completo.
    asian_session_return.loc[is_london_open] = day[is_london_open].map(asian_return_per_day).values
    asian_return_std.loc[is_london_open] = day[is_london_open].map(std_per_day).values
    zscore.loc[is_london_open] = day[is_london_open].map(zscore_per_day).values
    threshold.loc[is_london_open] = day[is_london_open].map(threshold_per_day).values

    # El nivel de recuperación depende solo de la sesión D-1, ya cerrada
    # antes de que empiece el día D: puede propagarse a todo el día D.
    exit_level = day.map(exit_level_per_day)

    out = pd.DataFrame(
        {
            "asian_session_return": asian_session_return,
            "asian_return_std": asian_return_std,
            "zscore": zscore,
            "threshold": threshold,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sesiones, k_sigma, hold_bars, asian_close_hour):
    ind = indicators(df, n_sesiones, k_sigma, hold_bars, asian_close_hour)
    hour = df.index.hour
    is_london_open = hour == asian_close_hour

    entries_raw = (is_london_open & (ind["zscore"] < -k_sigma)).fillna(False).to_numpy()
    exit_level_arr = ind["exit_level"].to_numpy()
    close_arr = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    current_exit_level = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                current_exit_level = exit_level_arr[i]
        else:
            bars_in_trade += 1
            recovered = (not np.isnan(current_exit_level)) and (close_arr[i] >= current_exit_level)
            timed_out = bars_in_trade >= hold_bars
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                current_exit_level = np.nan

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )