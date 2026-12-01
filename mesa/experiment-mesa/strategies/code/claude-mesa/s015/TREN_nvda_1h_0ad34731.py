import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w_anchor": (60, 160, "int"),
    "k_pos": (0.5, 0.95, "float"),
    "m_trail": (5, 20, "int"),
    "hold_mult": (3, 15, "int"),
}


def indicators(df, w_anchor, k_pos, m_trail, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    hour = df.index.hour

    # (a) posicion del cierre dentro del rango de la barra
    rng = high - low
    close_pos = (close - low) / rng.replace(0, np.nan)

    # barras elegibles: hora de broker entre 16 y 22 (contado abierto)
    eligible = pd.Series(np.isin(hour, [16, 17, 18, 19, 20, 21, 22]), index=df.index)

    # (b) ancla: media simple de los w_anchor cierres elegibles anteriores
    elig_close = close.where(eligible)
    anchor_mean = elig_close.rolling(w_anchor, min_periods=w_anchor).mean().shift(1)

    # (c) maximo de los high de las diez sesiones completas anteriores (constante, sin parametro)
    dates = pd.Series(df.index.date, index=df.index)
    daily_high = high.groupby(dates).max()
    daily_high.index = pd.to_datetime(daily_high.index)
    session_max10 = daily_high.rolling(10, min_periods=10).max().shift(1)
    date_ts = pd.to_datetime(dates)
    prior_session_max = date_ts.map(session_max10)
    prior_session_max.index = df.index

    # ventana de minimos para la salida, solo sobre barras elegibles
    elig_low = low.where(eligible)
    roll_min_low = elig_low.rolling(m_trail, min_periods=m_trail).min().shift(1)

    out = pd.DataFrame(
        {
            "close_pos": close_pos,
            "anchor_mean": anchor_mean,
            "prior_session_max": prior_session_max,
            "roll_min_low": roll_min_low,
            "eligible": eligible.astype(float),
            "hour": pd.Series(hour, index=df.index).astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_anchor, k_pos, m_trail, hold_mult):
    ind = indicators(df, w_anchor, k_pos, m_trail, hold_mult)

    hour = ind["hour"].values
    eligible = (ind["eligible"] > 0.5).values
    close_vals = df["close"].values
    close_pos_vals = ind["close_pos"].values
    anchor_mean_vals = ind["anchor_mean"].values
    prior_session_max_vals = ind["prior_session_max"].values
    roll_min_vals = ind["roll_min_low"].values

    is_entry_hour = hour == 22

    # Condicion de entrada completa (a) & (b) & (c), solo en la barra de hora 22
    entry_cond = (
        is_entry_hour
        & (close_pos_vals >= k_pos)
        & (close_vals > anchor_mean_vals)
        & (close_vals <= prior_session_max_vals)
    )
    entry_cond = np.where(
        np.isnan(close_pos_vals) | np.isnan(anchor_mean_vals) | np.isnan(prior_session_max_vals),
        False,
        entry_cond,
    )

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    max_hold = hold_mult * m_trail
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            if eligible[i]:
                bars_held += 1
                exit_signal = False
                rm = roll_min_vals[i]
                if not np.isnan(rm) and close_vals[i] < rm:
                    exit_signal = True
                if bars_held >= max_hold:
                    exit_signal = True
                if exit_signal:
                    exits_arr[i] = True
                    in_position = False
                    bars_held = 0
        else:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits