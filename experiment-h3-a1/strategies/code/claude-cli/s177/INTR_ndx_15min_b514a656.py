import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr": (0.1, 2.0, "float"),
    "range_pos_thresh": (0.15, 0.6, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, gap_atr, range_pos_thresh, hold_bars, stop_atr, atr_period):
    atr = _atr(df, atr_period)

    # Día calendario de cada barra -> permite detectar la primera barra de
    # cada sesión sin usar información futura (solo compara con la barra
    # anterior, ya cerrada).
    day = pd.Series(df.index.date, index=df.index)
    is_first_bar = day.ne(day.shift(1))
    is_first_bar.iloc[0] = True

    # Cierre de la ÚLTIMA barra de la sesión ANTERIOR, propagado a todas las
    # barras de la sesión actual. Se construye con el cierre diario ya
    # completo del día previo (shift(1) sobre los días, no sobre las barras),
    # por lo que en ningún bar se usa información que aún no existiese.
    daily_close = df.groupby(day)["close"].last()
    prev_daily_close = daily_close.shift(1)
    prev_session_close = day.map(prev_daily_close)
    prev_session_close = pd.Series(prev_session_close.values, index=df.index)

    # Hueco bajista expresado en múltiplos de ATR (positivo = hueco a la baja).
    gap_down_atr = (prev_session_close - df["close"]) / atr.replace(0, np.nan)

    # Posición del cierre dentro del propio rango de la barra (0 = mínimo,
    # 1 = máximo).
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    range_position = (df["close"] - df["low"]) / bar_range
    range_position = range_position.fillna(0.5)

    fire = (
        is_first_bar
        & atr.notna()
        & prev_session_close.notna()
        & (gap_down_atr > gap_atr)
        & (range_position <= range_pos_thresh)
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_session_close"] = prev_session_close
    out["gap_down_atr"] = gap_down_atr
    out["range_position"] = range_position
    out["is_first_bar"] = is_first_bar.astype(float)
    out["fire"] = fire.astype(float)
    return out


def generate_signals(df, gap_atr, range_pos_thresh, hold_bars, stop_atr, atr_period):
    ind = indicators(df, gap_atr, range_pos_thresh, hold_bars, stop_atr, atr_period)

    fire = ind["fire"].astype(bool)
    # La entrada se dispara en la apertura de la barra SIGUIENTE a la primera
    # barra de la sesión que cumple la condición (barra ya cerrada -> se
    # desplaza un paso hacia adelante, no hacia atrás).
    entries = fire.shift(1).fillna(False)

    atr = ind["atr"].values
    prev_session_close = ind["prev_session_close"].values
    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    n = len(df)

    entries_arr = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    target = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_atr
            hit_target = (not np.isnan(target)) and high[i] > target
            hit_stop = low[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_target or hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = open_[i]
            a = atr[i]
            entry_atr = a if not np.isnan(a) else 0.0
            target = prev_session_close[i]
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = entries.astype(bool)
    return entries, exits