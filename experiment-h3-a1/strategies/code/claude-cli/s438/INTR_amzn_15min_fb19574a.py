import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr_min": (0.1, 1.5, "float"),
    "atr_len": (10, 30, "int"),
    "confirm_bars": (1, 4, "int"),
    "stop_atr": (0.3, 2.5, "float"),
    "max_hold_bars": (2, 30, "int"),
}


def _daily_atr(df, atr_len):
    """ATR diario aproximado a partir de rangos de sesión, usando solo
    información de días anteriores (shift(1)) para evitar look-ahead."""
    day = df.index.normalize()
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()
    prev_close = daily_close.shift(1)

    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_close).abs()
    tr3 = (daily_low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_len, min_periods=atr_len).mean()
    # el ATR usado en el día D solo puede conocerse con datos hasta D-1
    atr_known = atr.shift(1)
    return atr_known, prev_close, day


def indicators(df, gap_atr_min, atr_len, confirm_bars, stop_atr, max_hold_bars):
    day = df.index.normalize()
    atr_known, prev_close, _ = _daily_atr(df, atr_len)

    day_open = df["open"].groupby(day).transform("first")
    bar_in_session = df.groupby(day).cumcount() + 1  # 1-indexado

    atr_map = df.index.to_series().apply(lambda ts: ts.normalize()).map(atr_known)
    prev_close_map = df.index.to_series().apply(lambda ts: ts.normalize()).map(prev_close)

    gap = day_open - prev_close_map
    gap_threshold = gap_atr_min * atr_map
    gap_ok = gap >= gap_threshold

    gap_not_closed = df["close"] > day_open

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["prev_close"] = prev_close_map
    out["atr_daily"] = atr_map
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["gap_ok"] = gap_ok.astype(float)
    out["bar_in_session"] = bar_in_session
    out["gap_not_closed"] = gap_not_closed.astype(float)
    out["stop_level_dist"] = stop_atr * atr_map
    return out


def generate_signals(df, gap_atr_min, atr_len, confirm_bars, stop_atr, max_hold_bars):
    ind = indicators(df, gap_atr_min, atr_len, confirm_bars, stop_atr, max_hold_bars)

    day = df.index.normalize()
    n_bars_in_day = df.groupby(day).size()
    total_bars_map = day.to_series().map(n_bars_in_day)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    closes = df["close"].to_numpy()
    lows = df["low"].to_numpy()
    bar_in_session = ind["bar_in_session"].to_numpy()
    gap_ok = ind["gap_ok"].to_numpy().astype(bool)
    gap_not_closed = ind["gap_not_closed"].to_numpy().astype(bool)
    stop_dist = ind["stop_level_dist"].to_numpy()
    total_bars_in_day = total_bars_map.to_numpy()
    day_codes = day.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_held = 0
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        new_day = (i == 0) or (day_codes[i] != day_codes[i - 1])
        if new_day and in_position:
            # cambio de sesión sin haber cerrado: forzar cierre en barra previa ya hecho,
            # pero por seguridad reseteamos estado (no debería ocurrir con la lógica de abajo)
            in_position = False
            entry_price = np.nan
            bars_held = 0

        if not in_position:
            is_confirm_bar = bar_in_session[i] == confirm_bars
            if is_confirm_bar and gap_ok[i] and gap_not_closed[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = closes[i]
                bars_held = 0
        else:
            bars_held += 1
            is_last_bar_of_session = bar_in_session[i] >= total_bars_in_day[i]
            hit_stop = (not math.isnan(stop_dist[i])) and (
                lows[i] <= entry_price - stop_dist[i]
            )
            hit_max_hold = bars_held >= max_hold_bars

            if is_last_bar_of_session or hit_stop or hit_max_hold:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits