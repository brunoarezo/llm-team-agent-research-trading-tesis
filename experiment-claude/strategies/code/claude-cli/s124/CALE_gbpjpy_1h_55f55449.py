import numpy as np
import pandas as pd

PARAM_SPACE = {
    "h_ini": (0, 20, "int"),
    "p_low": (0.10, 0.45, "float"),
    "hold_bars": (5, 60, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _weekly_context(df):
    """Componentes causales: id de semana ISO, rango semanal hasta la
    barra anterior y retorno acumulado de la semana hasta la barra anterior."""
    iso = df.index.isocalendar()
    week_id = (iso["year"].astype(int) * 100 + iso["week"].astype(int))
    week_id.index = df.index

    shifted_high = df["high"].groupby(week_id).shift(1)
    shifted_low = df["low"].groupby(week_id).shift(1)
    shifted_close = df["close"].groupby(week_id).shift(1)

    running_max_prev = shifted_high.groupby(week_id).cummax()
    running_min_prev = shifted_low.groupby(week_id).cummin()

    week_open = df["open"].groupby(week_id).transform("first")
    weekly_return_prev = shifted_close / week_open - 1.0

    return week_id, running_max_prev, running_min_prev, weekly_return_prev


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=14, min_periods=14).mean()


def indicators(df, h_ini, p_low, hold_bars, stop_atr):
    _, running_max_prev, running_min_prev, weekly_return_prev = _weekly_context(df)

    range_ = running_max_prev - running_min_prev
    range_safe = range_.replace(0.0, np.nan)
    p = (df["close"] - running_min_prev) / range_safe

    atr14 = _atr14(df)

    hour = pd.Series(df.index.hour, index=df.index)
    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    in_window = (hour >= h_ini) & (hour < h_ini + 4)

    out = pd.DataFrame(
        {
            "week_range_max_prev": running_max_prev,
            "week_range_min_prev": running_min_prev,
            "week_return_prev": weekly_return_prev,
            "week_range_position": p,
            "atr14": atr14,
            "is_friday_window": (is_friday & in_window).astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, h_ini, p_low, hold_bars, stop_atr):
    ind = indicators(df, h_ini, p_low, hold_bars, stop_atr)

    p = ind["week_range_position"]
    week_return_prev = ind["week_return_prev"]
    range_max_prev = ind["week_range_max_prev"]
    range_min_prev = ind["week_range_min_prev"]
    atr14 = ind["atr14"]

    hour = pd.Series(df.index.hour, index=df.index)
    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    in_window = (hour >= h_ini) & (hour < h_ini + 4)

    range_valid = (range_max_prev - range_min_prev) > 0

    cond_entry_raw = (
        is_friday
        & in_window
        & (p <= p_low)
        & (week_return_prev < 0)
        & range_valid
        & p.notna()
        & atr14.notna()
    ).to_numpy()

    close = df["close"].to_numpy()
    p_arr = p.to_numpy()
    atr_arr = atr14.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if cond_entry_raw[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_atr = atr_arr[i]
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(p_arr[i])) and (p_arr[i] >= 0.5)
            stopped = (
                (not np.isnan(entry_atr))
                and ((entry_price - close[i]) >= stop_atr * entry_atr)
            )
            timed_out = bars_held >= hold_bars

            if recovered or stopped or timed_out:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits