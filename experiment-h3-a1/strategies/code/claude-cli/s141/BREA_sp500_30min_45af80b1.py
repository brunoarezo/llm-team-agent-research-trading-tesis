import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_range_bars": (2, 8, "int"),
    "k_atr": (0.1, 2.0, "float"),
    "mult_tick": (0.8, 3.0, "float"),
    "hold_max": (5, 13, "int"),
    "atr_period": (5, 30, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_range_bars, k_atr, mult_tick, hold_max, atr_period):
    session = _session_id(df.index)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    bar_pos = session.groupby(session).cumcount() + 1

    # Rango de las primeras N barras: se va formando barra a barra usando
    # solo max/min acumulado dentro de la sesión hasta la barra actual,
    # y se "congela" una vez que se alcanzan N barras (expanding, no futuro).
    high_in_window = df["high"].where(bar_pos <= n_range_bars)
    low_in_window = df["low"].where(bar_pos <= n_range_bars)

    hr_running = high_in_window.groupby(session).cummax()
    lr_running = low_in_window.groupby(session).cummin()

    # Propagar hacia adelante el último valor calculado dentro de la ventana
    # (a partir de la barra N, el rango queda fijo para el resto de la sesión).
    hr = hr_running.groupby(session).ffill()
    lr = lr_running.groupby(session).ffill()

    breakout_level = hr + k_atr * atr

    # Volumen (tics) de la barra actual vs media de las N barras del rango
    vol_in_window = df["volume"].where(bar_pos <= n_range_bars)
    vol_window_mean_running = vol_in_window.groupby(session).expanding().mean().reset_index(level=0, drop=True)
    vol_range_mean = vol_window_mean_running.groupby(session).ffill()

    is_post_range = bar_pos > n_range_bars

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hr"] = hr
    out["lr"] = lr
    out["breakout_level"] = breakout_level
    out["vol_range_mean"] = vol_range_mean
    out["bar_pos"] = bar_pos
    out["is_post_range"] = is_post_range.astype(float)
    return out


def generate_signals(df, n_range_bars, k_atr, mult_tick, hold_max, atr_period):
    ind = indicators(df, n_range_bars, k_atr, mult_tick, hold_max, atr_period)
    session = _session_id(df.index)

    close = df["close"]
    hr = ind["hr"]
    breakout_level = ind["breakout_level"]
    vol_range_mean = ind["vol_range_mean"]
    is_post_range = ind["is_post_range"] > 0.5

    valid_ref = hr.notna() & breakout_level.notna() & vol_range_mean.notna()

    breakout_cond = (
        is_post_range
        & valid_ref
        & (close > breakout_level)
        & (df["volume"] > mult_tick * vol_range_mean)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entered_in_session = {}
    entry_bar_idx = {}
    entry_hr = {}

    sess_vals = session.values
    close_vals = close.values
    breakout_vals = breakout_cond.values
    hr_vals = hr.values

    for i in range(n):
        s = sess_vals[i]
        if s not in entered_in_session:
            entered_in_session[s] = False

        if not entered_in_session[s] and breakout_vals[i]:
            entries.iloc[i] = True
            entered_in_session[s] = True
            entry_bar_idx[s] = i
            entry_hr[s] = hr_vals[i]
            continue

        if entered_in_session[s]:
            eidx = entry_bar_idx[s]
            ref_hr = entry_hr[s]
            bars_held = i - eidx
            invalidated = close_vals[i] < ref_hr
            timed_out = bars_held >= hold_max

            is_last_bar_of_session = (i == n - 1) or (sess_vals[i + 1] != s)

            if invalidated or timed_out or is_last_bar_of_session:
                exits.iloc[i] = True
                entered_in_session[s] = False

    return entries, exits