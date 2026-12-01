import numpy as np
import pandas as pd

PARAM_SPACE = {
    "imp_win": (4, 40, "int"),
    "atr_n": (5, 40, "int"),
    "donchian_n": (10, 100, "int"),
    "ratio": (1.05, 3.0, "float"),
    "trail_atr": (1.0, 6.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df_a, df_b, imp_win, atr_n, donchian_n, ratio, trail_atr):
    atr_ag = _atr(df_a, atr_n)
    atr_au = _atr(df_b, atr_n)

    ret_ag = df_a["close"] - df_a["close"].shift(imp_win)
    ret_au = df_b["close"] - df_b["close"].shift(imp_win)

    imp_ag = ret_ag / atr_ag.replace(0, np.nan)
    imp_au = ret_au / atr_au.replace(0, np.nan)

    donchian_high = df_a["high"].shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    breakout = df_a["close"] > donchian_high
    idiosyncratic = imp_ag > (ratio * imp_au.abs())

    out = pd.DataFrame(index=df_a.index)
    out["atr_ag"] = atr_ag
    out["atr_au"] = atr_au
    out["imp_ag"] = imp_ag
    out["imp_au"] = imp_au
    out["donchian_high"] = donchian_high
    out["breakout"] = breakout
    out["idiosyncratic"] = idiosyncratic
    return out


def generate_signals(df_a, df_b, imp_win, atr_n, donchian_n, ratio, trail_atr):
    ind = indicators(df_a, df_b, imp_win, atr_n, donchian_n, ratio, trail_atr)

    long_trigger = (ind["breakout"] & ind["idiosyncratic"]).fillna(False)

    n = len(df_a)
    entries_long = long_trigger.copy()
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    close = df_a["close"].values
    atr_vals = ind["atr_ag"].values
    trigger_vals = long_trigger.values

    in_position = False
    bars_held = 0
    running_max = -np.inf

    exits_long_arr = np.zeros(n, dtype=bool)
    entries_long_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if close[i] > running_max:
                running_max = close[i]

            atr_i = atr_vals[i]
            trail_stop = running_max - trail_atr * atr_i if np.isfinite(atr_i) else -np.inf
            hit_trail = np.isfinite(trail_stop) and close[i] < trail_stop
            hit_time = bars_held >= _hold_max(imp_win, donchian_n)

            if hit_trail or hit_time:
                exits_long_arr[i] = True
                in_position = False
                bars_held = 0
                running_max = -np.inf
                continue

        if not in_position and trigger_vals[i]:
            entries_long_arr[i] = True
            in_position = True
            bars_held = 0
            running_max = close[i]

    entries_long = pd.Series(entries_long_arr, index=df_a.index)
    exits_long = pd.Series(exits_long_arr, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short


def _hold_max(imp_win, donchian_n):
    # hold_max se deriva de los parámetros de ventana ya declarados,
    # evitando un sexto parámetro libre pero manteniendo el límite temporal
    # de la salida sensible a imp_win y donchian_n.
    return int(max(imp_win, donchian_n) * 2)