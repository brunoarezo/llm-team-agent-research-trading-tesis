import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "form_bars": (150, 700, "int"),
    "confirm_bars": (2, 15, "int"),
    "max_hold_bars": (100, 1000, "int"),
}


def indicators(df_a, df_b, form_bars, confirm_bars, max_hold_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(form_bars))
    ret_b = np.log(close_b / close_b.shift(form_bars))
    diff = ret_a - ret_b

    sign = pd.Series(np.sign(diff.values), index=diff.index)
    sign = sign.replace(0, np.nan).ffill()

    # cuenta cuántas barras consecutivas se sostiene el signo actual
    same_as_prev = sign.eq(sign.shift(1))
    streak = same_as_prev.astype(float)
    # reinicia el conteo cada vez que cambia el signo
    grp = (~same_as_prev).cumsum()
    run_length = streak.groupby(grp).cumcount() + 1
    run_length = run_length.where(sign.notna())

    confirmed_up = (sign == 1) & (run_length >= confirm_bars)
    confirmed_down = (sign == -1) & (run_length >= confirm_bars)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["sign"] = sign
    out["run_length"] = run_length
    out["confirmed_up"] = confirmed_up
    out["confirmed_down"] = confirmed_down
    return out


def generate_signals(df_a, df_b, form_bars, confirm_bars, max_hold_bars):
    ind = indicators(df_a, df_b, form_bars, confirm_bars, max_hold_bars)
    idx = df_a.index
    n = len(idx)

    confirmed_up = ind["confirmed_up"].to_numpy()
    confirmed_down = ind["confirmed_down"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0=flat, 1=largo spread, -1=corto spread
    bars_in_pos = 0

    for i in range(n):
        up = bool(confirmed_up[i])
        down = bool(confirmed_down[i])
        # nunca ambos a la vez (mutuamente excluyentes por construcción de sign)

        if state == 0:
            if up:
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif down:
                entries_short[i] = True
                state = -1
                bars_in_pos = 0
        elif state == 1:
            bars_in_pos += 1
            if down:
                exits_long[i] = True
                entries_short[i] = True
                state = -1
                bars_in_pos = 0
            elif bars_in_pos >= max_hold_bars:
                exits_long[i] = True
                state = 0
                bars_in_pos = 0
        elif state == -1:
            bars_in_pos += 1
            if up:
                exits_short[i] = True
                entries_long[i] = True
                state = 1
                bars_in_pos = 0
            elif bars_in_pos >= max_hold_bars:
                exits_short[i] = True
                state = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short