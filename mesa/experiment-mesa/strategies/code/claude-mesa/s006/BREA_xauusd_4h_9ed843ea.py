import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (4, 20, "int"),
    "n_base": (5, 24, "int"),
    "hold": (12, 40, "int"),
    "w_stop": (4, 16, "int"),
    "tol": (0.0, 0.01, "float"),
}


def indicators(df, n_break, n_base, hold, w_stop, tol):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    break_level = high.shift(1).rolling(window=n_break).max()

    base_r_low_min = low.shift(1).rolling(window=n_base).min()
    base_r_high_max = high.shift(1).rolling(window=n_base).max()

    base_p_low_min = low.shift(1 + n_base).rolling(window=n_base).min()
    base_p_high_max = high.shift(1 + n_base).rolling(window=n_base).max()

    floor_rising = base_r_low_min - base_p_low_min
    ceiling_room = base_p_high_max * (1.0 + tol) - base_r_high_max

    stop_level = low.shift(1).rolling(window=w_stop).min()

    out = pd.DataFrame(index=df.index)
    out["break_level"] = break_level
    out["base_r_low_min"] = base_r_low_min
    out["base_r_high_max"] = base_r_high_max
    out["base_p_low_min"] = base_p_low_min
    out["base_p_high_max"] = base_p_high_max
    out["floor_rising"] = floor_rising
    out["ceiling_room"] = ceiling_room
    out["stop_level"] = stop_level
    out["close"] = close
    return out


def generate_signals(df, n_break, n_base, hold, w_stop, tol):
    ind = indicators(df, n_break, n_base, hold, w_stop, tol)
    close = df["close"]
    idx = df.index

    cond_break = close > ind["break_level"]
    cond_floor = ind["floor_rising"] > 0
    cond_ceiling = ind["ceiling_room"] >= 0

    raw_signal = cond_break & cond_floor & cond_ceiling
    raw_signal = raw_signal.fillna(False)

    hour = pd.Series(idx, index=idx).apply(
        lambda ts: ts.hour if hasattr(ts, "hour") else -1
    )
    is_midnight = hour == 0

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    n = len(idx)
    in_position = False
    entry_pos = -1

    for i in range(n):
        if not in_position:
            if raw_signal.iloc[i] and not is_midnight.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
        else:
            bars_since_entry = i - entry_pos
            time_exit = bars_since_entry >= hold

            stop_val = ind["stop_level"].iloc[i]
            stop_exit = (not np.isnan(stop_val)) and (close.iloc[i] < stop_val)

            exit_triggered = time_exit or stop_exit

            if exit_triggered:
                if is_midnight.iloc[i]:
                    # posponer el cierre a la barra siguiente (04:00)
                    if i + 1 < n:
                        exits.iloc[i + 1] = True
                        in_position = False
                        entry_pos = -1
                    else:
                        # no hay barra siguiente disponible; cerrar aqui
                        exits.iloc[i] = True
                        in_position = False
                        entry_pos = -1
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_pos = -1

    return entries, exits