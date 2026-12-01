import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "open_window": (2, 12, "int"),
    "range_mult": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}

_MARKET_OPEN = pd.Timestamp("09:30").time()
_MARKET_CLOSE = pd.Timestamp("16:00").time()
_LAST_BAR_START = pd.Timestamp("15:45").time()  # ultima barra de 15min antes del cierre


def _session_structure(df):
    idx = df.index
    t_arr = np.array(idx.time)
    day = idx.normalize()

    is_regular = (t_arr >= _MARKET_OPEN) & (t_arr < _MARKET_CLOSE)
    is_postclose = t_arr >= _MARKET_CLOSE
    is_premarket = t_arr < _MARKET_OPEN
    is_night = is_postclose | is_premarket

    # las barras de la tarde/noche (t >= cierre) pertenecen a la sesion
    # nocturna del dia SIGUIENTE; las de la madrugada (t < apertura)
    # pertenecen a la sesion nocturna del dia en curso.
    shift_days = np.where(is_postclose, 1, 0)
    trading_day = day + pd.to_timedelta(shift_days, unit="D")

    trading_day = pd.Series(trading_day, index=idx)
    is_regular = pd.Series(is_regular, index=idx)
    is_night = pd.Series(is_night, index=idx)
    is_last_bar = is_regular & pd.Series(t_arr == _LAST_BAR_START, index=idx)

    return trading_day, is_night, is_regular, is_last_bar


def indicators(df, open_window, range_mult, atr_n, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    trading_day, is_night, is_regular, is_last_bar = _session_structure(df)

    # nivel estructural: min/max de la sesion nocturna de cada dia, formado
    # enteramente antes de que empiece la sesion regular de ese mismo dia.
    night_low = low.where(is_night)
    night_high = high.where(is_night)

    min_on_by_day = night_low.groupby(trading_day).min()
    max_on_by_day = night_high.groupby(trading_day).max()

    min_on = trading_day.map(min_on_by_day)
    max_on = trading_day.map(max_on_by_day)
    min_on.index = df.index
    max_on.index = df.index

    # rango verdadero y ATR causal: media de las atr_n barras PREVIAS,
    # sin incluir la barra actual.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_ref = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    range_threshold = range_mult * atr_ref
    stop_level = min_on - stop_atr * atr_ref

    bars_since_open = is_regular.groupby(trading_day).cumsum().where(is_regular)
    in_open_window = (is_regular & (bars_since_open <= open_window)).astype(float)

    sweep_condition = (
        (low < min_on) & (close > min_on) & ((high - low) > range_threshold)
    ).astype(float)

    out = pd.DataFrame(
        {
            "min_on": min_on,
            "max_on": max_on,
            "true_range": tr,
            "atr_ref": atr_ref,
            "range_threshold": range_threshold,
            "stop_level": stop_level,
            "bars_since_open": bars_since_open,
            "in_open_window": in_open_window,
            "sweep_condition": sweep_condition,
        },
        index=df.index,
    )

    return out


def generate_signals(df, open_window, range_mult, atr_n, hold_max, stop_atr):
    ind = indicators(df, open_window, range_mult, atr_n, hold_max, stop_atr)
    trading_day, is_night, is_regular, is_last_bar = _session_structure(df)

    close = df["close"].to_numpy()
    min_on = ind["min_on"].to_numpy()
    max_on = ind["max_on"].to_numpy()
    atr_ref = ind["atr_ref"].to_numpy()
    bars_since_open = ind["bars_since_open"].to_numpy()
    sweep = ind["sweep_condition"].to_numpy()

    reg = is_regular.to_numpy()
    last_bar = is_last_bar.to_numpy()
    day = trading_day.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entered_today = False
    current_day = None
    entry_day = None
    max_on_trade = np.nan
    stop_level_trade = np.nan
    bars_held = 0

    for i in range(n):
        d = day[i]

        if d != current_day:
            current_day = d
            entered_today = False

        if in_position:
            bars_held += 1
            hit_target = close[i] > max_on_trade
            hit_stop = close[i] < stop_level_trade
            hit_time = bars_held >= hold_max
            hit_day_end = bool(last_bar[i]) or (d != entry_day)

            if hit_target or hit_stop or hit_time or hit_day_end:
                exits[i] = True
                in_position = False
                entry_day = None
                bars_held = 0
            continue

        if (
            not entered_today
            and reg[i]
            and not math.isnan(bars_since_open[i])
            and 1 <= bars_since_open[i] <= open_window
            and not math.isnan(min_on[i])
            and not math.isnan(atr_ref[i])
            and sweep[i] > 0.5
        ):
            entries[i] = True
            in_position = True
            entered_today = True
            entry_day = d
            max_on_trade = max_on[i]
            stop_level_trade = min_on[i] - stop_atr * atr_ref[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits