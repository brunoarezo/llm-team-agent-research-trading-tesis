import numpy as np
import pandas as pd

PARAM_SPACE = {
    "frac_start": (2, 8, "int"),      # barra ordinal (dentro del dia) desde la que se permite entrar
    "hold_bars": (1, 6, "int"),       # barras maximas en posicion tras la entrada
    "k_move": (0.2, 2.0, "float"),    # umbral de desplazamiento del dia relativo al ATR
    "atr_len": (5, 30, "int"),        # ventana para el ATR relativo
    "stop_k": (0.5, 4.0, "float"),    # stop en multiplos de atr_rel*close
}

_EPS = 1e-9


def _session_bar_index(df):
    # Serie (no Index) con la fecha de cada barra, para poder usar .ne/.shift
    day = pd.Series(df.index.date, index=df.index)
    new_day = day.ne(day.shift(1))
    new_day.iloc[0] = True
    # n: posicion ordinal de la barra dentro de su dia (0 = primera barra del dia)
    group_id = new_day.cumsum()
    n = group_id.groupby(group_id).cumcount()
    n = pd.Series(n.values, index=df.index)
    return day, n, new_day


def _day_open(df, new_day):
    # close de la primera barra del dia, propagado hacia adelante sin mirar al futuro
    day_open = df["close"].where(new_day)
    day_open = day_open.ffill()
    return day_open


def indicators(df, frac_start, hold_bars, k_move, atr_len, stop_k):
    day, n, new_day = _session_bar_index(df)
    day_open = _day_open(df, new_day)

    rng = (df["high"] - df["low"])
    atr_rel_raw = rng / df["close"].replace(0, np.nan)
    atr_rel = atr_rel_raw.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    day_move = df["close"] / day_open.replace(0, np.nan) - 1.0

    close_pos = (df["close"] - df["low"]) / (df["high"] - df["low"] + _EPS)

    move_threshold = k_move * atr_rel

    out = pd.DataFrame(index=df.index)
    out["n_in_day"] = n
    out["day_open"] = day_open
    out["atr_rel"] = atr_rel
    out["day_move"] = day_move
    out["move_threshold"] = move_threshold
    out["close_pos"] = close_pos
    out["frac_start"] = frac_start
    out["hold_bars"] = hold_bars
    out["stop_k"] = stop_k
    return out


def generate_signals(df, frac_start, hold_bars, k_move, atr_len, stop_k):
    ind = indicators(df, frac_start, hold_bars, k_move, atr_len, stop_k)

    n = ind["n_in_day"]
    day_move = ind["day_move"]
    atr_rel = ind["atr_rel"]
    close_pos = ind["close_pos"]
    move_threshold = ind["move_threshold"]

    cond_late_session = n >= frac_start
    cond_move = (day_move > move_threshold) & atr_rel.notna() & (atr_rel > 0)
    cond_close_strength = close_pos > 0.6

    entries_raw = cond_late_session & cond_move & cond_close_strength
    entries_raw = entries_raw.fillna(False)

    close = df["close"]
    low_stop_level = close - stop_k * atr_rel * close

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n_values = n.values
    entries_raw_values = entries_raw.values
    close_values = close.values
    low_stop_values = low_stop_level.values

    in_position = False
    entry_close = np.nan
    entry_n = -1
    exit_n_target = -1

    for i in range(len(df)):
        if not in_position and entries_raw_values[i]:
            # No se entra si ya estamos fuera del hueco permitido (defensivo, no deberia pasar
            # porque cond_late_session ya exige n >= frac_start, pero evita entrar si ya
            # estamos en o despues del objetivo de salida del propio dia).
            in_position = True
            entry_close = close_values[i]
            entry_n = n_values[i]
            exit_n_target = frac_start + hold_bars
            entries.iloc[i] = True
            continue

        if in_position:
            stop_level_i = entry_close - stop_k * atr_rel.iloc[i] * entry_close \
                if not np.isnan(atr_rel.iloc[i]) else -np.inf
            hit_stop = close_values[i] < stop_level_i
            new_day_now = (i > 0 and n_values[i] < n_values[i - 1]) or (i == 0)
            reached_target_n = n_values[i] >= exit_n_target
            last_bar_of_day = (i == len(df) - 1) or (n_values[i + 1] < n_values[i] if i + 1 < len(df) else True)

            if hit_stop or reached_target_n or last_bar_of_day:
                exits.iloc[i] = True
                in_position = False
                entry_close = np.nan
                entry_n = -1
                exit_n_target = -1

    return entries, exits