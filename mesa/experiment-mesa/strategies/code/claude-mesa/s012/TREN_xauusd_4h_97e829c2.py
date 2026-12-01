import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_er": (6, 32, "int"),
    "er_min": (0.15, 0.50, "float"),
    "er_max": (0.55, 0.95, "float"),
}


def indicators(df, w_er, er_min, er_max):
    close = df["close"]

    disp = close - close.shift(w_er)
    diffs = close.diff().abs()
    camino = diffs.rolling(window=w_er, min_periods=w_er).sum()

    er = disp / camino.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["disp"] = disp
    out["camino"] = camino
    out["er"] = er
    out["er_min"] = er_min
    out["er_max"] = er_max
    return out


def generate_signals(df, w_er, er_min, er_max):
    close = df["close"]
    ind = indicators(df, w_er, er_min, er_max)
    er = ind["er"]

    not_midnight = df.index.hour != 0

    long_cond = (er >= er_min) & (er <= er_max) & not_midnight
    long_cond = long_cond.fillna(False)

    donchian_min_prev8 = close.shift(1).rolling(window=8, min_periods=8).min()
    donchian_exit = (close < donchian_min_prev8).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    pending_exit = False

    long_cond_arr = long_cond.values
    donchian_exit_arr = donchian_exit.values
    not_midnight_arr = not_midnight

    for i in range(n):
        is_operable = not_midnight_arr[i]

        if in_position:
            bars_in_position += 1
            cycle_exceeded = bars_in_position >= 30
            if pending_exit or donchian_exit_arr[i] or cycle_exceeded:
                if is_operable:
                    exits.iloc[i] = True
                    in_position = False
                    bars_in_position = 0
                    pending_exit = False
                else:
                    pending_exit = True
            continue

        if (not in_position) and long_cond_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_position = 0
            pending_exit = False

    return entries, exits